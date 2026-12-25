#version 330 core
// Bloom upsample: 3x3 tent filter of the smaller level. The result is ADDED (GL_ONE, GL_ONE blending)
// onto the next larger level, so after the last step level 0 holds the sum of glows of every size.

in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uSrc;
uniform vec2  uTexel;    // 1 / size of the (smaller) source texture
uniform float uRadius;   // 1.0 = tight, larger = softer

vec3 tap(vec2 o) { return texture(uSrc, vUV + o * uTexel * uRadius).rgb; }

void main() {
    vec3 c = tap(vec2(-1.0, -1.0)) + tap(vec2(1.0, -1.0)) + tap(vec2(-1.0, 1.0)) + tap(vec2(1.0, 1.0))
    + 2.0 * (tap(vec2(0.0, -1.0)) + tap(vec2(-1.0, 0.0)) + tap(vec2(1.0, 0.0)) + tap(vec2(0.0, 1.0)))
    + 4.0 * tap(vec2(0.0, 0.0));
    fragColor = vec4(c / 16.0, 1.0);
}