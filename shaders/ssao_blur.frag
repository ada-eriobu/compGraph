#version 330 core
// Removes the 4x4 noise pattern of the SSAO pass with a 4x4 box blur. Each tap is weighted by how close its
// depth is to the centre pixel, so occlusion does not bleed over silhouette edges (a plain blur would give halos).

in vec2 vUV;
out vec4 fragColor;

uniform sampler2D uAO;
uniform sampler2D uDepth;
uniform vec2 uTexel;
uniform mat4 uProj;

float viewZ(float d) { return -uProj[3][2] / (d * 2.0 - 1.0 + uProj[2][2]); }

void main() {
    float dc = texture(uDepth, vUV).r;
    if (dc >= 0.99999) { fragColor = vec4(1.0); return; }
    float zc = viewZ(dc);

    float sum = 0.0, wsum = 0.0;
    for (int x = -2; x < 2; ++x)
    for (int y = -2; y < 2; ++y) {
        vec2 uv = vUV + vec2(float(x) + 0.5, float(y) + 0.5) * uTexel;   // 4x4 window centred on the pixel
        float d = texture(uDepth, uv).r;
        float w = (d >= 0.99999) ? 0.0 : 1.0 / (1.0 + 300.0 * abs(viewZ(d) - zc) / abs(zc));
        sum  += texture(uAO, uv).r * w;
        wsum += w;
    }
    fragColor = vec4(wsum > 0.0 ? sum / wsum : 1.0);
}