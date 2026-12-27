#version 330 core
// Final pass: scene (linear HDR) + bloom -> exposure -> tone mapping -> gamma -> screen.

in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uScene;
uniform sampler2D uBloom;
uniform sampler2D uAO;
uniform int   uAOOn;
uniform int   uAODebug;
uniform sampler2D uShadowVis;
uniform int   uShadowDebug;     // show the ray-traced shadow visibility buffer instead of the image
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

    // Ambient occlusion. At night almost all the visible light is the moon and the lit windows, so the occlusion
    // is multiplied onto the whole pixel (not only the tiny ambient term). Bright, emissive pixels are protected:
    // a lit window must not get "dirty" corners just because it sits next to an edge.
    float ao = (uAOOn == 1) ? texture(uAO, vUV).r : 1.0;
    if (uAODebug == 1) { fragColor = vec4(vec3(ao), 1.0); return; }
    if (uShadowDebug == 1) { fragColor = vec4(vec3(texture(uShadowVis, vUV).r), 1.0); return; }
    float emissiveProtect = smoothstep(0.8, 2.0, max(c.r, max(c.g, c.b)));
    c *= mix(ao, 1.0, emissiveProtect);
    if (uBloomOn == 1) c += texture(uBloom, vUV).rgb * uBloomIntensity;

    c = toneMap(c * uExposure);
    c = pow(c, vec3(1.0 / 2.2));
    c += (hash12(gl_FragCoord.xy) - 0.5) / 255.0;    // dither: hides banding in the dark gradients of a night scene
    fragColor = vec4(c, 1.0);
}
