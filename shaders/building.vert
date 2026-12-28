#version 330 core

layout(location = 0) in vec3 aPos;      // unit cube in [-1, 1]^3 (shared mesh)
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUV;       // unused: UVs are rebuilt in world space in the fragment shader

uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
uniform mat4 lightSpaceMatrix;

out vec3 vWorld;
out vec3 vNormal;
out vec3 vViewNormal;
out vec2 vUV;            // only used by cars: x = paint colour, y = part type   // normal in view space, written to the G-buffer for SSAO
out vec4 vLightPos;
flat out vec3 vCenter;   // building centre in world space
flat out vec3 vHalf;     // building half extents (the model matrix is translate * scale)

void main() {
    vec4 world = model * vec4(aPos, 1.0);
    vWorld    = world.xyz;
    // The mesh is axis aligned, so for a unit normal the non-uniform scale only changes its length
    vNormal   = normalize(mat3(model) * aNormal);
    vViewNormal = mat3(view) * vNormal;
    vUV = aUV;
    vLightPos = lightSpaceMatrix * world;
    vCenter   = model[3].xyz;
    vHalf     = vec3(length(model[0].xyz), length(model[1].xyz), length(model[2].xyz));
    gl_Position = projection * view * world;
}
