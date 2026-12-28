#version 330 core
// ===========================================================================================
// Ray-traced soft shadows from the moon, treated as an AREA light (a small disc in the sky).
//
// For every pixel: shoot 16 shadow rays from the surface towards random points on the light's disc and count how many
// reach it. The result is visibility in 0..1. Shadows come out sharp where the occluder touches the ground and
// soften the farther away it is - real penumbrae that a shadow map can only fake with a blur.
// The occluders are all buildings of the infinite city (city_grid.glsl) and the bot (capsules). The 16 samples are
// rotated differently per pixel (interleaved gradient noise); the noise is removed by the depth-aware blur that follows.
// ===========================================================================================

in vec2 vUV;
layout(location = 0) out vec4 fragColor;

uniform sampler2D uDepth;
uniform sampler2D uNormal;            // xyz = view-space normal
uniform mat4  uProj;
uniform mat4  uInvView;
uniform vec3  lightDir;               // towards the moon
uniform float uLightTan;              // tan of the angular radius of the light disc
uniform int   uCapCount;
uniform vec4  uCapA[16];
uniform vec4  uCapB[16];
uniform vec4  uBotBound;              // xyz = centre, w = radius of a sphere that contains the whole bot
uniform int   uBoxCount;              // cars as boxes
uniform vec4  uBoxC[24];
uniform vec4  uBoxH[24];
uniform vec4  uBoxCol[24];

#include "city_grid.glsl"
#include "capsules.glsl"
#include "boxes.glsl"

const int kSamples = 16;

float viewZ(float d) { return -uProj[3][2] / (d * 2.0 - 1.0 + uProj[2][2]); }

float gradientNoise(vec2 p) {         // Jimenez's interleaved gradient noise: cheap, well distributed per-pixel rotation
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

// Is the point 'p' on the bot itself? (inside, or just outside, one of its capsules)
bool onBot(vec3 p) {
    if (distance(p, uBotBound.xyz) > uBotBound.w) return false;
    for (int i = 0; i < uCapCount; ++i) {
        vec3 a = uCapA[i].xyz, ab = uCapB[i].xyz - a;
        float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-8), 0.0, 1.0);
        if (distance(p, a + ab * t) < uCapA[i].w * 1.15) return true;
    }
    return false;
}

bool blockedByBot(vec3 ro, vec3 rd) {
    if (uCapCount == 0) return false;
    if (raySphere(ro, rd, uBotBound.xyz, uBotBound.w) < 0.0) return false;       // most rays never get near the bot
    for (int i = 0; i < uCapCount; ++i)
    if (rayCapsule(ro, rd, uCapA[i].xyz, uCapB[i].xyz, uCapA[i].w) > 0.0) return true;
    return false;
}

bool blockedByCars(vec3 ro, vec3 rd) {
    for (int i = 0; i < uBoxCount; ++i) {
        vec3 n;
        if (rayBox(ro, rd, uBoxC[i].xyz, uBoxH[i].xyz, n) > 0.0) return true;
    }
    return false;
}

void main() {
    float d = texture(uDepth, vUV).r;
    if (d >= 0.99999) { fragColor = vec4(1.0); return; }

    vec3 L  = normalize(lightDir);
    vec3 Nw = normalize(mat3(uInvView) * normalize(texture(uNormal, vUV).xyz));
    if (dot(Nw, L) <= 0.0) { fragColor = vec4(1.0); return; }                     // faces away from the moon: nothing to shadow

    float z  = viewZ(d);
    vec2 ndc = vUV * 2.0 - 1.0;
    vec3 Pv  = vec3(ndc.x * (-z) / uProj[0][0], ndc.y * (-z) / uProj[1][1], z);
    vec3 Pw  = (uInvView * vec4(Pv, 1.0)).xyz;
    vec3 ro  = Pw + Nw * 0.05;

    // orthonormal frame around the light direction, to place samples on the light's disc
    vec3 T = normalize(cross(abs(L.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), L));
    vec3 B = cross(L, T);
    float rot = 6.2831853 * gradientNoise(gl_FragCoord.xy);

    bool selfBot = onBot(ro);        // a point on the bot must not be shadowed by the bot's own (slightly fatter) proxy

    // Step 1: 5 rays: the centre of the light and 4 on its rim. If they all agree the pixel is fully lit or fully in
    // shadow (true for the vast majority of pixels) and we are done. Only penumbra pixels pay for step 2.
    float agree = 0.0;
    for (int k = 0; k < 5; ++k) {
        vec3 Ls = L;
        if (k > 0) { float ang = rot + float(k) * 1.5707963; Ls = normalize(L + (T * cos(ang) + B * sin(ang)) * uLightTan); }
        CityHit h;
        bool blocked = traceCity(ro, Ls, 400.0, h) || (!selfBot && blockedByBot(ro, Ls)) || blockedByCars(ro, Ls);
        agree += blocked ? 0.0 : 1.0;
    }
    if (agree == 0.0 || agree == 5.0) { fragColor = vec4(agree / 5.0); return; }

    // Step 2: penumbra. 16 rays spread evenly over the light's disc (Vogel spiral), rotated per pixel.
    float lit = 0.0;
    for (int i = 0; i < kSamples; ++i) {
        float r  = sqrt((float(i) + 0.5) / float(kSamples));
        float th = float(i) * 2.39996323 + rot;                                   // golden angle
        vec3 Ls  = normalize(L + (T * (r * cos(th)) + B * (r * sin(th))) * uLightTan);
        CityHit h;
        bool blocked = traceCity(ro, Ls, 400.0, h) || (!selfBot && blockedByBot(ro, Ls)) || blockedByCars(ro, Ls);
        lit += blocked ? 0.0 : 1.0;
    }
    fragColor = vec4(lit / float(kSamples));
}
