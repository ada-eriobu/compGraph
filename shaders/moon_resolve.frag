#version 330 core
// Adds the moon's light back to the HDR scene: unshadowed moonlight (written by the scene shaders) times visibility.
// Visibility is either the ray-traced soft shadow (uUseRT = 1) or the shadow map's value stored next to the moonlight.
in vec2 vUV;
out vec4 fragColor;
uniform sampler2D uMoon;
uniform sampler2D uVis;
uniform int uUseRT;
void main() {
    vec4 m = texture(uMoon, vUV);
    float vis = (uUseRT == 1) ? texture(uVis, vUV).r : m.a;
    fragColor = vec4(m.rgb * vis, 1.0);
}
