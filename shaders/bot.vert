#version 330 core

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUV;        // unused (the bot has no textures)
layout(location = 3) in vec4 aJoints;    // indices of the 4 influencing joints
layout(location = 4) in vec4 aWeights;   // their weights

uniform mat4 model;                      // rig space -> world (position, heading, scale)
uniform mat4 view;
uniform mat4 projection;
uniform mat4 lightSpaceMatrix;
uniform mat4 jointMatrices[64];          // globalJointTransform * inverseBindMatrix

out vec3 vWorld;
out vec3 vNormal;
out vec3 vViewNormal;
out vec4 vLightPos;

void main() {
    // Linear blend skinning (as in Lab 4)
    mat4 skin =
    aWeights.x * jointMatrices[int(aJoints.x + 0.5)] +
    aWeights.y * jointMatrices[int(aJoints.y + 0.5)] +
    aWeights.z * jointMatrices[int(aJoints.z + 0.5)] +
    aWeights.w * jointMatrices[int(aJoints.w + 0.5)];

    vec4 world = model * (skin * vec4(aPos, 1.0));
    vWorld    = world.xyz;
    vNormal   = normalize(mat3(model) * (mat3(skin) * aNormal));   // model has uniform scale, so this is safe
    vViewNormal = mat3(view) * vNormal;
    vLightPos = lightSpaceMatrix * world;
    gl_Position = projection * view * world;
}
