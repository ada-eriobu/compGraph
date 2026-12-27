#version 330 core

in vec3 vWorld;
in vec3 vNormal;
in vec3 vViewNormal;
in vec4 vLightPos;

uniform sampler2D shadowMap;     // unit 1, same shadow map as the buildings
uniform vec3  baseColor;         // glTF material colour (linear)
uniform float glow;              // > 0 on the glowing joints
uniform vec3  cameraPos;
uniform vec3  lightDir;          // towards the moon
uniform vec3  lightColor;
uniform vec3  fogColor;          // LINEAR colour (same as the clear colour of the HDR scene buffer)
uniform float fogDensity;

layout(location = 0) out vec4 fragColor;
layout(location = 1) out vec4 fragNormal;    // view-space normal (for SSAO)
layout(location = 2) out vec4 fragMoon;      // unshadowed moonlight (rgb) + shadow-map visibility (a), see building.frag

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

void main() {
    vec3 N = normalize(vNormal);
    vec3 L = normalize(lightDir);
    vec3 V = normalize(cameraPos - vWorld);
    vec3 Nv = normalize(vViewNormal);
    if (dot(N, V) < 0.0) { N = -N; Nv = -Nv; }   // the glTF materials are double sided

    float sh  = shadowFactor(N, L);
    float ndl = max(dot(N, L), 0.0);

    vec3 moon = lightColor * 0.45;
    // A bit more fill than the buildings get: the bot is the hero of the shot and must read against the dark street
    vec3 amb  = mix(vec3(0.020, 0.024, 0.040), vec3(0.060, 0.080, 0.140), N.y * 0.5 + 0.5);

    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 48.0) * 0.5 * step(0.0, ndl);

    // everything except the moon ...
    vec3 col = baseColor * amb;
    // Cool rim light so the silhouette separates from the background
    float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    col += vec3(0.10, 0.40, 0.60) * rim * 0.6;
    // Glowing joints (these bloom in the post-processing pass)
    col += vec3(0.10, 0.85, 1.00) * glow * 2.5;
    // ... and the moon's share, unshadowed (added back later with a visibility term)
    vec3 moonT = baseColor * moon * ndl + moon * spec;

    // output stays linear HDR: tone mapping + gamma happen in post_composite.frag
    float d   = distance(cameraPos, vWorld);
    float fog = clamp(1.0 - exp(-pow(d * fogDensity, 2.0)), 0.0, 1.0);
    fragColor  = vec4(mix(col, fogColor, fog), 1.0);
    fragMoon   = vec4(moonT * (1.0 - fog), sh);
    fragNormal = vec4(Nv, 0.0);    // alpha = mirror weight: the bot is not a mirror
}
