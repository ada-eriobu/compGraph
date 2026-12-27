#version 330 core

in vec3 vWorld;
in vec3 vNormal;
in vec3 vViewNormal;
in vec4 vLightPos;
flat in vec3 vCenter;
flat in vec3 vHalf;

uniform sampler2DArray facadeArray;   // unit 0: facade0..5 (sRGB, mirrored repeat)
uniform sampler2D      shadowMap;     // unit 1: raw depth from the light, compared manually

uniform int   texLayer;       // which facade image this building uses
uniform int   isGlass;        // 1 = glass tower (dense curtain wall, mirror-like), 0 = stone building
uniform int   isGround;       // 1 = the street slab
uniform int   facadeStyle;    // 0 = night windows + facade detail, 1 = raw facade textures, 2 = windows only
uniform int   rtReflections;  // 1 = reflections come from the ray tracer (rt_reflect.frag), 0 = cheap fake sky

uniform vec3  cameraPos;
uniform vec3  lightDir;       // unit vector pointing TOWARDS the light (moon)
uniform vec3  lightColor;
uniform vec3  fogColor;       // LINEAR colour, same as the clear colour of the HDR scene buffer
uniform float fogDensity;

layout(location = 0) out vec4 fragColor;     // linear HDR colour
layout(location = 1) out vec4 fragNormal;    // view-space normal (xyz, for SSAO + ray tracing) and mirror weight (a)
layout(location = 2) out vec4 fragMoon;      // the moon's light as if nothing blocked it (rgb) + shadow-map visibility (a)

#include "building_common.glsl"

// ---------- shadow map lookup with 3x3 PCF ----------
float shadowFactor(vec3 N, vec3 L) {
    vec3 p = vLightPos.xyz / vLightPos.w * 0.5 + 0.5;
    if (p.z > 1.0) return 1.0;
    float bias = max(0.0020 * (1.0 - dot(N, L)), 0.0005);
    vec2 texel = 1.0 / vec2(textureSize(shadowMap, 0));
    float lit = 0.0;
    for (int x = -1; x <= 1; ++x)
    for (int y = -1; y <= 1; ++y) {
        float d = texture(shadowMap, p.xy + vec2(x, y) * texel).r;
        lit += (p.z - bias > d) ? 0.0 : 1.0;
    }
    return lit / 9.0;
}

// Very cheap stand-in for a reflected night sky: only used when the ray tracer is switched off (key 4)
vec3 fakeSky(vec3 r, vec3 L) {
    float h = clamp(r.y, 0.0, 1.0);
    vec3 sky = mix(vec3(0.05, 0.06, 0.11), vec3(0.01, 0.015, 0.04), sqrt(h));
    sky += vec3(1.2, 1.3, 1.6) * pow(max(dot(r, L), 0.0), 220.0);
    return sky;
}

void main() {
    vec3 N = normalize(vNormal);
    vec3 L = normalize(lightDir);
    vec3 V = normalize(cameraPos - vWorld);

    // size of one pixel on this surface, in world units (derivatives must be taken outside any branch)
    float footprint = max(length(dFdx(vWorld)), length(dFdy(vWorld)));

    Surface s;
    if (isGround == 1)  s = groundSurface(vWorld.xz);
    else if (N.y > 0.5) s = roofSurface(vWorld);
    else                s = wallSurface(N, vWorld, vCenter, vHalf, texLayer, isGlass == 1, footprint);

    float sh  = shadowFactor(N, L);
    // Light is split in two: everything except the moon (ambient, windows) goes to the colour buffer; the moon's
    // contribution goes to its own buffer, UNSHADOWED, and is added back later multiplied by a visibility term.
    // That visibility comes from the ray tracer (soft shadows) or, with key 5, from the shadow map above.
    vec3 base  = shadeSurface(s, N, V, L, lightColor, 0.0, isGround == 1);
    vec3 moonT = max(shadeSurface(s, N, V, L, lightColor, 1.0, isGround == 1) - base, vec3(0.0));

    if (rtReflections == 0) {
        float fres = 0.04 + 0.96 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
        base += fakeSky(reflect(-V, N), L) * fres * s.mirror * 3.0;
    }

    // ---- exponential-squared fog toward the clear colour. The output stays LINEAR and unclamped (HDR):
    //      exposure, tone mapping and gamma are applied once, in post_composite.frag ----
    float d   = distance(cameraPos, vWorld);
    float fog = clamp(1.0 - exp(-pow(d * fogDensity, 2.0)), 0.0, 1.0);
    fragColor  = vec4(mix(base, fogColor, fog), 1.0);
    fragMoon   = vec4(moonT * (1.0 - fog), sh);
    // the ray tracer reads the normal and how mirror-like this pixel is (alpha) from this buffer
    fragNormal = vec4(normalize(vViewNormal), (rtReflections == 1) ? s.mirror : 0.0);
}
