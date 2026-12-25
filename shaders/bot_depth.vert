#version 330 core
// Shadow pass for the skinned bot: same skinning as bot.vert, output is only the light-space position.

layout(location = 0) in vec3 aPos;
layout(location = 3) in vec4 aJoints;
layout(location = 4) in vec4 aWeights;

uniform mat4 model;
uniform mat4 lightSpaceMatrix;
uniform mat4 jointMatrices[64];

void main() {
    mat4 skin =
    aWeights.x * jointMatrices[int(aJoints.x + 0.5)] +
    aWeights.y * jointMatrices[int(aJoints.y + 0.5)] +
    aWeights.z * jointMatrices[int(aJoints.z + 0.5)] +
    aWeights.w * jointMatrices[int(aJoints.w + 0.5)];
    gl_Position = lightSpaceMatrix * model * (skin * vec4(aPos, 1.0));
}