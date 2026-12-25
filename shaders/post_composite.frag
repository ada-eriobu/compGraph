#version 330 core
// Final pass: scene (linear HDR) + bloom -> exposure -> tone mapping -> gamma -> screen.

in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uScene;
uniform sampler2D uBloom;
uniform int   uBloomOn;
uniform float uBloomIntensity;
uniform float uExposure;

// Filmic tone curve (Narkowicz's fit of the ACES curve): compresses bright HDR values smoothly instead of clipping them
vec3 toneMap(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

void main() {
    vec3 c = texture(uScene, vUV).rgb;
    if (uBloomOn == 1) c += texture(uBloom, vUV).rgb * uBloomIntensity;

    c = toneMap(c * uExposure);
    c = pow(c, vec3(1.0 / 2.2));
    c += (hash12(gl_FragCoord.xy) - 0.5) / 255.0;    // dither: hides banding in the dark gradients of a night scene
    fragColor = vec4(c, 1.0);
}