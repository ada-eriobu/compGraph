#version 330 core
// ===========================================================================================
// Ray-traced mirror reflections (hybrid rendering).
//
// The rasteriser has already drawn the frame. For every pixel it marked as mirror-like (alpha of the normal
// buffer: glass towers, windows, wet street patches) this pass
//   1. rebuilds the surface point and normal from the depth + normal buffers,
//   2. shoots ONE ray along the mirror direction into the scene,
//   3. shades what it hits with the same code the rasteriser uses (building_common.glsl),
//   4. adds that light on top of the frame (GL_ONE, GL_ONE blending into the HDR scene buffer).
// The scene the rays see: every building of the infinite city (city_grid.glsl), the street plane,
// the bot (as 15 capsules fitted to its skinned mesh) and the night sky with the moon.
// ===========================================================================================

in vec2 vUV;
layout(location = 0) out vec4 fragColor;

uniform sampler2D uDepth;
uniform sampler2D uNormal;            // xyz = view-space normal, a = how mirror-like the pixel is
uniform sampler2DArray facadeArray;   // for the stone detail of reflected walls
uniform int   facadeStyle;
uniform mat4  uProj;
uniform mat4  uInvView;
uniform vec3  uCamPos;
uniform vec3  lightDir;
uniform vec3  lightColor;
uniform vec3  fogColor;               // linear
uniform float fogDensity;
uniform int   uCapCount;
uniform vec4  uCapA[16];              // xyz = start, w = radius
uniform vec4  uCapB[16];              // xyz = end
uniform int   uBoxCount;              // cars as boxes
uniform vec4  uBoxC[24];
uniform vec4  uBoxH[24];
uniform vec4  uBoxCol[24];

#include "city_grid.glsl"
#include "capsules.glsl"
#include "boxes.glsl"
#include "building_common.glsl"

// ---------------------------------------------------------------------------------------------
// Whole scene
// ---------------------------------------------------------------------------------------------
struct Hit {
    int   kind;      // 0 sky, 1 building, 2 street, 3 bot, 4 car
    int   box;       // which car box (kind 4)
    float t;
    vec3  N;
    CityHit city;
};

Hit traceScene(vec3 ro, vec3 rd, float tmax) {
    Hit h;
    h.kind = 0; h.box = 0; h.t = tmax; h.N = vec3(0.0, 1.0, 0.0);
    h.city.t = tmax; h.city.N = vec3(0.0); h.city.center = vec3(0.0); h.city.halfExt = vec3(0.0); h.city.layer = 0; h.city.tower = false;

    float tGround = (rd.y < -1e-5) ? -ro.y / rd.y : 1e30;
    float tLimit  = min(tmax, tGround);

    if (traceCity(ro, rd, tLimit, h.city)) { h.kind = 1; h.t = h.city.t; h.N = h.city.N; }
    else if (tGround < tmax)               { h.kind = 2; h.t = tGround;  h.N = vec3(0.0, 1.0, 0.0); }

    for (int i = 0; i < uCapCount; ++i) {
        float t = rayCapsule(ro, rd, uCapA[i].xyz, uCapB[i].xyz, uCapA[i].w);
        if (t > 0.0 && t < h.t) {
            h.kind = 3; h.t = t;
            vec3 p = ro + rd * t, a = uCapA[i].xyz, ab = uCapB[i].xyz - a;
            float l2 = max(dot(ab, ab), 1e-8);
            h.N = normalize(p - (a + ab * clamp(dot(p - a, ab) / l2, 0.0, 1.0)));
        }
    }
    for (int i = 0; i < uBoxCount; ++i) {
        vec3 n;
        float t = rayBox(ro, rd, uBoxC[i].xyz, uBoxH[i].xyz, n);
        if (t > 0.0 && t < h.t) { h.kind = 4; h.t = t; h.N = n; h.box = i; }
    }
    return h;
}

vec3 skyRadiance(vec3 rd) {
    vec3 L = normalize(lightDir);
    float m = dot(rd, L);
    vec3 sky = fogColor;                                                             // same as the background of the frame
    sky += vec3(1.0, 1.05, 1.2) * (smoothstep(0.9993, 0.99965, m) * 8.0             // the moon disc ...
    + pow(max(m, 0.0), 160.0) * 0.35);               // ... and its halo
    return sky;
}

// Light leaving the surface that a ray hit, towards the ray origin. distToCam = distance camera -> ray origin.
vec3 hitRadiance(Hit h, vec3 ro, vec3 rd, float distToCam) {
    vec3 P = ro + rd * h.t;
    vec3 V = -rd;
    vec3 L = normalize(lightDir);
    vec3 col;
    if (h.kind == 1) {
        float footprint = max(0.05, 0.004 * (distToCam + h.t));     // reflections are small on screen: filter more
        Surface s = (h.N.y > 0.5) ? roofSurface(P)
        : wallSurface(h.N, P, h.city.center, h.city.halfExt, h.city.layer, h.city.tower, footprint);
        col = shadeSurface(s, h.N, V, L, lightColor, 1.0, false);
    } else if (h.kind == 2) {
        col = shadeSurface(groundSurface(P.xz), h.N, V, L, lightColor, 1.0, true);
    } else if (h.kind == 4) {
        // a car: glossy paint or glass, with its head/tail lights
        vec4 cc = uBoxCol[h.box];
        Surface s;
        s.albedo = cc.rgb; s.emissive = vec3(0.0); s.specAmt = (cc.w > 0.5) ? 1.0 : 0.9; s.shininess = (cc.w > 0.5) ? 200.0 : 110.0; s.mirror = 0.0;
        col = shadeSurface(s, h.N, V, L, lightColor, 1.0, false);
        float dirTag = uBoxH[h.box].w;                                   // only the body box has lights
        if (dirTag != 0.0) {
            vec3 hh = uBoxH[h.box].xyz;
            bool alongX = hh.x > hh.z;
            float f = dot(h.N, alongX ? vec3(dirTag, 0.0, 0.0) : vec3(0.0, 0.0, dirTag));   // +1 front face, -1 rear face
            if (abs(f) > 0.9) {
                vec3 rel = P - uBoxC[h.box].xyz;
                float lat = alongX ? rel.z : rel.x, lw = alongX ? hh.z : hh.x;
                if (abs(lat) > 0.4 * lw && abs(lat) < 0.95 * lw && abs(rel.y - 0.08) < 0.14)
                col += (f > 0.0) ? vec3(1.0, 0.92, 0.75) * 6.0 : vec3(1.0, 0.04, 0.03) * 3.5;
            }
        }
    } else {
        // the bot: teal body lit by the moon, plus its cyan glow and rim light
        Surface s;
        s.albedo = vec3(0.097, 0.42, 0.52); s.emissive = vec3(0.0); s.specAmt = 0.5; s.shininess = 48.0; s.mirror = 0.0;
        col = shadeSurface(s, h.N, V, L, lightColor, 1.0, false);
        col += vec3(0.10, 0.40, 0.60) * pow(1.0 - max(dot(h.N, V), 0.0), 3.0) * 0.6 + vec3(0.05, 0.4, 0.5);
    }
    float dTotal = distToCam + h.t;
    float fog = 1.0 - exp(-pow(dTotal * fogDensity, 2.0));
    return mix(col, fogColor, clamp(fog, 0.0, 1.0));
}

float viewZ(float d) { return -uProj[3][2] / (d * 2.0 - 1.0 + uProj[2][2]); }

void main() {
    float d = texture(uDepth, vUV).r;
    if (d >= 0.99999) discard;
    vec4 nr = texture(uNormal, vUV);
    float r0 = nr.a;
    if (r0 < 0.01) discard;                                           // not a mirror-like pixel: no ray at all

    // rebuild the surface point (world space) and its normal from the G-buffer
    float z  = viewZ(d);
    vec2 ndc = vUV * 2.0 - 1.0;
    vec3 Pv  = vec3(ndc.x * (-z) / uProj[0][0], ndc.y * (-z) / uProj[1][1], z);
    vec3 Pw  = (uInvView * vec4(Pv, 1.0)).xyz;
    vec3 Nw  = normalize(mat3(uInvView) * normalize(nr.xyz));
    vec3 V   = normalize(uCamPos - Pw);
    float distToCam = distance(uCamPos, Pw);

    // Fresnel: mirror-like surfaces reflect more at grazing angles
    float fres   = pow(1.0 - max(dot(Nw, V), 0.0), 5.0);
    float weight = r0 * (0.30 + 0.70 * fres);
    weight *= 1.0 - (1.0 - exp(-pow(distToCam * fogDensity, 2.0)));    // the surface itself fades into the fog, so does its reflection

    vec3 R  = reflect(-V, Nw);
    vec3 ro = Pw + Nw * 0.04;                                          // lift the origin off the surface
    Hit h = traceScene(ro, R, 500.0);
    vec3 radiance = (h.kind == 0) ? skyRadiance(R) : hitRadiance(h, ro, R, distToCam);

    fragColor = vec4(radiance * weight, 1.0);
}
