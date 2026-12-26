#version 330 core
// Screen-space ambient occlusion (hemisphere sampling).
// For every pixel: rebuild its view-space position from the depth buffer, place sample points in a
// hemisphere above the surface (oriented by the normal, randomly rotated per pixel) and count how many of
// them lie BEHIND what the depth buffer says is visible there. More hidden samples = more occluded.

in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uDepth;
uniform sampler2D uNormal;     // view-space normals
uniform sampler2D uNoise;      // 4x4 random rotation vectors, tiled over the screen
uniform vec3  uKernel[16];     // sample offsets inside a unit hemisphere, denser near the centre
uniform mat4  uProj;
uniform vec2  uNoiseScale;     // screen size / 4
uniform float uRadius;         // world units
uniform float uBias;           // world units, avoids self-occlusion acne
uniform float uPower;          // contrast of the final occlusion

// depth buffer value [0,1] -> view-space z (negative in front of the camera)
float viewZ(float d) { return -uProj[3][2] / (d * 2.0 - 1.0 + uProj[2][2]); }

vec3 viewPos(vec2 uv, float z) {
    vec2 ndc = uv * 2.0 - 1.0;
    return vec3(ndc.x * (-z) / uProj[0][0], ndc.y * (-z) / uProj[1][1], z);
}

void main() {
    float d = texture(uDepth, vUV).r;
    if (d >= 0.99999) { fragColor = vec4(1.0); return; }          // sky / empty space

    float z   = viewZ(d);
    vec3  P   = viewPos(vUV, z);
    vec3  N   = normalize(texture(uNormal, vUV).xyz);
    vec3  rnd = vec3(texture(uNoise, vUV * uNoiseScale).xy, 0.0);

    // tangent frame around the normal, rotated randomly per pixel (Gram-Schmidt)
    vec3 T = normalize(rnd - N * dot(rnd, N));
    vec3 B = cross(N, T);
    mat3 TBN = mat3(T, B, N);

    float occlusion = 0.0;
    for (int i = 0; i < 16; ++i) {
        vec3 samplePos = P + TBN * uKernel[i] * uRadius;

        vec4 clip = uProj * vec4(samplePos, 1.0);
        vec2 suv  = clip.xy / clip.w * 0.5 + 0.5;
        float sceneZ = viewZ(texture(uDepth, suv).r);

        // occluded if the visible surface at that pixel is in front of the sample point ...
        float hit = (sceneZ >= samplePos.z + uBias) ? 1.0 : 0.0;
        // ... but ignore occluders that are far away from the shaded point (e.g. a distant wall behind a ledge)
        float range = smoothstep(0.0, 1.0, uRadius / max(abs(P.z - sceneZ), 1e-4));
        occlusion += hit * range;
    }
    float ao = 1.0 - occlusion / 16.0;
    fragColor = vec4(pow(clamp(ao, 0.0, 1.0), uPower));
}