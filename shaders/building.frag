#version 330 core

in vec3 vWorldPos;
in vec3 vWorldNormal;
in vec2 vUV;
in vec4 vFragPosLightSpace;

uniform sampler2DArray facadeArray;
uniform sampler2D shadowMap;

uniform int texLayer;
uniform int isGlass;

uniform vec3 cameraPos;
uniform vec3 lightDir;      // normalized direction *toward* the light (or from light; see main.cpp)
uniform vec3 lightColor;
uniform vec3 fogColor;
uniform float fogDensity;

out vec4 fragColor;

float calcShadow(vec4 fragPosLS, vec3 N, vec3 L) {
    vec3 projCoords = fragPosLS.xyz / fragPosLS.w;
    projCoords = projCoords * 0.5 + 0.5;

    if (projCoords.z > 1.0) return 0.0;
    if (projCoords.x < 0.0 || projCoords.x > 1.0 ||
        projCoords.y < 0.0 || projCoords.y > 1.0) {
        return 0.0;
    }

    float bias = max(0.003 * (1.0 - dot(N, L)), 0.0005);
    vec2 texelSize = 1.0 / vec2(textureSize(shadowMap, 0));

    float shadow = 0.0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            float closestDepth = texture(shadowMap, projCoords.xy + vec2(x, y) * texelSize).r;
            shadow += (projCoords.z - bias > closestDepth) ? 1.0 : 0.0;
        }
    }
    return shadow / 9.0;
}

void main() {
    vec3 N = normalize(vWorldNormal);
    vec3 V = normalize(cameraPos - vWorldPos);
    vec3 L = normalize(lightDir);

    vec3 albedo = texture(facadeArray, vec3(vUV, float(texLayer))).rgb;

    // Ambient (kept modest for a night-time city)
    vec3 ambient = 0.12 * albedo;

    // Diffuse + Blinn-Phong specular
    float NdotL = max(dot(N, L), 0.0);
    vec3 diffuse = NdotL * albedo * lightColor;

    vec3 H = normalize(L + V);
    float specPower = (isGlass == 1) ? 128.0 : 32.0;
    float specStrength = (isGlass == 1) ? 0.9 : 0.25;
    float spec = pow(max(dot(N, H), 0.0), specPower);
    vec3 specular = specStrength * spec * lightColor;

    float shadow = calcShadow(vFragPosLightSpace, N, L);

    // Simple neon/window emissive boost so HDR bloom has bright highlights
    float luma = dot(albedo, vec3(0.2126, 0.7152, 0.0722));
    vec3 emissive = (luma > 0.72) ? albedo * 1.8 : vec3(0.0);

    vec3 color = ambient + (1.0 - shadow) * (diffuse + specular) + emissive;

    // Glass tinting (helps visually distinguish reflective facades before RT blend)
    if (isGlass == 1) {
        color = mix(color, vec3(0.25, 0.45, 0.65), 0.25);
    }

    // Exponential squared fog to mask chunk loading/unloading
    float dist = length(cameraPos - vWorldPos);
    float fogFactor = 1.0 - exp(-pow(dist * fogDensity, 2.0));
    fogFactor = clamp(fogFactor, 0.0, 1.0);
    color = mix(color, fogColor, fogFactor);

    fragColor = vec4(color, 1.0);
}