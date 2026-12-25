#version 330 core
// Bloom downsample: 13 bilinear taps arranged so that every output pixel blends a 4x4 neighbourhood
// without aliasing. The very first pass (full-res -> half-res) also
//   * keeps only the part of the image brighter than a threshold (soft knee), and
//   * weights each tap group by 1/(1+luma) ("Karis average") so a single very bright pixel cannot
//     flicker the whole bloom.

in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uSrc;
uniform vec2  uTexel;       // 1 / size of the SOURCE texture
uniform int   uFirst;       // 1 for the scene -> level 0 pass
uniform float uThreshold;
uniform float uKnee;

float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

vec3 prefilter(vec3 c) {
    float br   = max(max(c.r, c.g), c.b);
    float soft = clamp(br - uThreshold + uKnee, 0.0, 2.0 * uKnee);
    soft = soft * soft / (4.0 * uKnee + 1e-4);
    float contrib = max(soft, br - uThreshold) / max(br, 1e-4);
    return c * contrib;
}

vec3 fetch(vec2 offsetInTexels) {
    vec3 c = texture(uSrc, vUV + offsetInTexels * uTexel).rgb;
    return (uFirst == 1) ? prefilter(c) : c;
}

void main() {
    vec3 A = fetch(vec2(-2.0, -2.0)), B = fetch(vec2(0.0, -2.0)), C = fetch(vec2(2.0, -2.0));
    vec3 D = fetch(vec2(-1.0, -1.0)), E = fetch(vec2(1.0, -1.0));
    vec3 F = fetch(vec2(-2.0,  0.0)), G = fetch(vec2(0.0,  0.0)), H = fetch(vec2(2.0,  0.0));
    vec3 I = fetch(vec2(-1.0,  1.0)), J = fetch(vec2(1.0,  1.0));
    vec3 K = fetch(vec2(-2.0,  2.0)), L = fetch(vec2(0.0,  2.0)), M = fetch(vec2(2.0,  2.0));

    // five overlapping groups of four taps: the centre group counts for half, the four corners for 1/8 each
    vec3 g0 = (D + E + I + J) * 0.25;
    vec3 g1 = (A + B + F + G) * 0.25;
    vec3 g2 = (B + C + G + H) * 0.25;
    vec3 g3 = (F + G + K + L) * 0.25;
    vec3 g4 = (G + H + L + M) * 0.25;

    vec3 result;
    if (uFirst == 1) {
        float w0 = 0.5   / (1.0 + luma(g0));
        float w1 = 0.125 / (1.0 + luma(g1));
        float w2 = 0.125 / (1.0 + luma(g2));
        float w3 = 0.125 / (1.0 + luma(g3));
        float w4 = 0.125 / (1.0 + luma(g4));
        result = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / (w0 + w1 + w2 + w3 + w4);
    } else {
        result = g0 * 0.5 + (g1 + g2 + g3 + g4) * 0.125;
    }
    fragColor = vec4(result, 1.0);
}