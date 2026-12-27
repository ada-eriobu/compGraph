#pragma once
// ---------------------------------------------------------------------------
// Bot: the skinned glTF character from Lab 4, turned into a reusable class.
//
// What is kept from the lab:   glTF loading, VAO binding, inverse-bind-matrix skinning,
//                              keyframe lookup + slerp, joint matrices uploaded as a uniform array.
// What is new for the project: (1) the jog is played IN PLACE and looped over exactly one stride,
//                              (2) a standing idle pose is blended in when the bot stops,
//                              (3) the bot is lit/shadowed/fogged like the city and casts shadows.
//
// main.cpp must define TINYGLTF_IMPLEMENTATION (and the NO_STB switches) before including this header.
// ---------------------------------------------------------------------------
#include <glad/gl.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/gtc/quaternion.hpp>
#include <tiny_gltf.h>

#include <render/shader.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#define BUFFER_OFFSET(i) ((char *)NULL + (i))

// Everything the bot shader needs to light the bot the same way as the buildings
struct SceneLighting {
    glm::mat4 view, projection, lightSpace;
    glm::vec3 cameraPos, lightDir, lightColor, fogColor;
    float     fogDensity = 0.0f;
    GLuint    shadowMap  = 0;      // depth texture rendered from the moon
};

struct Bot {
    // ---- Numbers measured from bot.gltf (analysed offline, see the notes in the report) ----------
    static constexpr float kRigHeight      = 63.5f;    // height of the skinned mesh in rig units
    static constexpr float kLoopStart      = 15.6f;    // clip time (s) where one clean stride begins ...
    static constexpr float kLoopLength     = 3.0f;     // ... and its length: the jog repeats seamlessly after 3 s
    static constexpr float kIdleClipTime   = 16.9333f; // clip time where both feet pass each other (arms relaxed)
    static constexpr float kRigGroundSpeed = 8.4f;     // rig units the planted foot travels per clip-second
    static constexpr float kAnimToRig      = 0.5f;     // the clip's hip bob is authored ~2x larger than the rest skeleton
    static constexpr float kLiftJog        = 1.15f;    // lowest vertex of the jog above y=0 (rig units)
    static constexpr float kLiftIdle       = -0.55f;   // same for the standing pose

    // ---- How big the bot is in the city, and how fast it travels --------------------------------
    // The clip is a slow-motion jog (the planted foot only moves 8.4 units per clip-second), so to avoid
    // foot sliding the ground speed has to follow from the playback rate: speed = 8.4 * scale * rate.
    static constexpr float kWorldHeight  = 6.0f;                    // city units (a floor is ~4 units)
    static constexpr float kScale        = kWorldHeight / kRigHeight;
    static constexpr float kWalkRate     = 4.0f;                    // clip seconds per real second
    static constexpr float kSprintRate   = 8.0f;
    static constexpr float kWalkSpeed    = kRigGroundSpeed * kScale * kWalkRate;
    static constexpr float kSprintSpeed  = kRigGroundSpeed * kScale * kSprintRate;

    // ---- GL objects ---------------------------------------------------------------------------
    GLuint programID = 0, depthProgramID = 0;
    GLint  uModel = -1, uView = -1, uProj = -1, uLightSpace = -1, uJoints = -1;
    GLint  uCamPos = -1, uLightDir = -1, uLightColor = -1, uFogColor = -1, uFogDensity = -1;
    GLint  uShadowMap = -1, uBaseColor = -1, uGlow = -1;
    GLint  dModel = -1, dLightSpace = -1, dJoints = -1;

    tinygltf::Model model;

    struct PrimitiveObject {
        GLuint vao = 0;
        std::map<int, GLuint> vbos;
        glm::vec3 baseColor = glm::vec3(0.5f);   // glTF material baseColorFactor (linear)
        float     glow      = 0.0f;              // > 0 for the glowing joint parts
    };
    std::vector<PrimitiveObject> primitiveObjects;

    struct SkinObject {
        std::vector<glm::mat4> inverseBindMatrices;   // geometry -> space of the joint (bind pose)
        std::vector<glm::mat4> globalJointTransforms; // joint -> model space (animated)
        std::vector<glm::mat4> jointMatrices;         // global * inverseBind: what the shader needs
    };
    std::vector<SkinObject> skinObjects;

    struct SamplerObject {
        std::vector<float>     input;    // keyframe times
        std::vector<glm::vec4> output;   // keyframe values
        int interpolation = 0;
    };
    struct AnimationObject { std::vector<SamplerObject> samplers; };
    std::vector<AnimationObject> animationObjects;

    // A full set of local node transforms (translation / rotation / scale per glTF node)
    struct Pose {
        std::vector<glm::vec3> t;
        std::vector<glm::quat> r;
        std::vector<glm::vec3> s;
    };
    Pose restPose, idlePose;
    int   hipsNode  = -1;
    float hipsMeanY = 0.0f;       // average hip height in the clip, used to keep only the "bob"
    float currentBlend = 0.0f;    // 0 = standing idle, 1 = full jog
    bool  depthPass = false;
    std::vector<glm::mat4> nodeTransforms;

    // =============================================================================================
    //  Lab 4 code (unchanged in spirit): node transforms, skinning, keyframes
    // =============================================================================================
    glm::mat4 getNodeTransform(const tinygltf::Node& node) {
        glm::mat4 transform(1.0f);
        if (node.matrix.size() == 16) {
            transform = glm::make_mat4(node.matrix.data());
        } else {
            if (node.translation.size() == 3)
                transform = glm::translate(transform, glm::vec3(node.translation[0], node.translation[1], node.translation[2]));
            if (node.rotation.size() == 4) {
                glm::quat q((float)node.rotation[3], (float)node.rotation[0], (float)node.rotation[1], (float)node.rotation[2]);
                transform *= glm::mat4_cast(q);
            }
            if (node.scale.size() == 3)
                transform = glm::scale(transform, glm::vec3(node.scale[0], node.scale[1], node.scale[2]));
        }
        return transform;
    }

    void computeLocalNodeTransform(const tinygltf::Model& m, int nodeIndex, std::vector<glm::mat4>& local) {
        const tinygltf::Node& node = m.nodes[nodeIndex];
        local[nodeIndex] = getNodeTransform(node);
        for (int child : node.children) computeLocalNodeTransform(m, child, local);
    }

    void computeGlobalNodeTransform(const tinygltf::Model& m, const std::vector<glm::mat4>& local,
                                    int nodeIndex, const glm::mat4& parent, std::vector<glm::mat4>& global) {
        glm::mat4 g = parent * local[nodeIndex];   // global = parent * local
        global[nodeIndex] = g;
        for (int child : m.nodes[nodeIndex].children) computeGlobalNodeTransform(m, local, child, g, global);
    }

    std::vector<SkinObject> prepareSkinning(const tinygltf::Model& m) {
        std::vector<SkinObject> out;
        for (size_t i = 0; i < m.skins.size(); i++) {
            SkinObject so;
            const tinygltf::Skin& skin = m.skins[i];

            const tinygltf::Accessor& accessor = m.accessors[skin.inverseBindMatrices];
            assert(accessor.type == TINYGLTF_TYPE_MAT4);
            const tinygltf::BufferView& bufferView = m.bufferViews[accessor.bufferView];
            const tinygltf::Buffer& buffer = m.buffers[bufferView.buffer];
            const float* ptr = reinterpret_cast<const float*>(buffer.data.data() + accessor.byteOffset + bufferView.byteOffset);

            so.inverseBindMatrices.resize(accessor.count);
            for (size_t j = 0; j < accessor.count; j++) {
                float mm[16];
                memcpy(mm, ptr + j * 16, 16 * sizeof(float));
                so.inverseBindMatrices[j] = glm::make_mat4(mm);
            }
            assert(skin.joints.size() == accessor.count);

            so.globalJointTransforms.resize(skin.joints.size());
            so.jointMatrices.resize(skin.joints.size());

            // The skeleton is rooted at joints[0] (the hips) with an identity parent. That drops the
            // armature's big scale/offset, which is exactly what puts the character at a sane size at the origin.
            int root = skin.joints[0];
            std::vector<glm::mat4> local(m.nodes.size(), glm::mat4(1.0f)), global(m.nodes.size(), glm::mat4(1.0f));
            computeLocalNodeTransform(m, root, local);
            computeGlobalNodeTransform(m, local, root, glm::mat4(1.0f), global);
            for (size_t j = 0; j < skin.joints.size(); j++) {
                so.globalJointTransforms[j] = global[skin.joints[j]];
                so.jointMatrices[j] = so.globalJointTransforms[j] * so.inverseBindMatrices[j];
            }
            out.push_back(so);
        }
        return out;
    }

    int findKeyframeIndex(const std::vector<float>& times, float animationTime) const {
        int left = 0, right = (int)times.size() - 1;
        while (left <= right) {
            int mid = (left + right) / 2;
            if (mid + 1 < (int)times.size() && times[mid] <= animationTime && animationTime < times[mid + 1]) return mid;
            else if (times[mid] > animationTime) right = mid - 1;
            else left = mid + 1;
        }
        return (int)times.size() - 2;
    }

    std::vector<AnimationObject> prepareAnimation(const tinygltf::Model& m) {
        std::vector<AnimationObject> out;
        for (const auto& anim : m.animations) {
            AnimationObject ao;
            for (const auto& sampler : anim.samplers) {
                SamplerObject so;
                const tinygltf::Accessor& inA = m.accessors[sampler.input];
                const tinygltf::BufferView& inV = m.bufferViews[inA.bufferView];
                const tinygltf::Buffer& inB = m.buffers[inV.buffer];
                assert(inA.componentType == TINYGLTF_COMPONENT_TYPE_FLOAT);
                assert(inA.type == TINYGLTF_TYPE_SCALAR);

                so.input.resize(inA.count);
                const unsigned char* inPtr = &inB.data[inV.byteOffset + inA.byteOffset];
                int stride = inA.ByteStride(inV);
                for (size_t i = 0; i < inA.count; ++i) so.input[i] = *reinterpret_cast<const float*>(inPtr + i * stride);

                const tinygltf::Accessor& outA = m.accessors[sampler.output];
                const tinygltf::BufferView& outV = m.bufferViews[outA.bufferView];
                const tinygltf::Buffer& outB = m.buffers[outV.buffer];
                assert(outA.componentType == TINYGLTF_COMPONENT_TYPE_FLOAT);
                const unsigned char* outPtr = &outB.data[outV.byteOffset + outA.byteOffset];

                so.output.resize(outA.count);
                for (size_t i = 0; i < outA.count; ++i) {
                    if (outA.type == TINYGLTF_TYPE_VEC3)      memcpy(&so.output[i], outPtr + i * 3 * sizeof(float), 3 * sizeof(float));
                    else if (outA.type == TINYGLTF_TYPE_VEC4) memcpy(&so.output[i], outPtr + i * 4 * sizeof(float), 4 * sizeof(float));
                    else std::cout << "Unsupported accessor type ..." << std::endl;
                }
                ao.samplers.push_back(so);
            }
            out.push_back(ao);
        }
        return out;
    }

    // =============================================================================================
    //  New: poses. The lab's updateAnimation() is split in three steps so poses can be edited/blended:
    //  samplePose (read the clip)  ->  makeInPlace / blend  ->  buildNodeTransforms + updateSkinning
    // =============================================================================================
    Pose makeRestPose() const {
        Pose p;
        const size_t n = model.nodes.size();
        p.t.assign(n, glm::vec3(0.0f));
        p.s.assign(n, glm::vec3(1.0f));
        p.r.assign(n, glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
        for (size_t i = 0; i < n; ++i) {
            const tinygltf::Node& node = model.nodes[i];
            if (node.translation.size() == 3) p.t[i] = glm::vec3(node.translation[0], node.translation[1], node.translation[2]);
            if (node.rotation.size() == 4)    p.r[i] = glm::quat((float)node.rotation[3], (float)node.rotation[0], (float)node.rotation[1], (float)node.rotation[2]);
            if (node.scale.size() == 3)       p.s[i] = glm::vec3(node.scale[0], node.scale[1], node.scale[2]);
        }
        return p;
    }

    // Evaluate animation 0 at an absolute clip time. Same keyframe search + lerp/slerp as the lab.
    void samplePose(float clipTime, Pose& pose) const {
        pose = restPose;   // nodes that are not animated keep their rest values
        const tinygltf::Animation& anim = model.animations[0];
        const AnimationObject& ao = animationObjects[0];
        const int n = (int)model.nodes.size();

        for (const auto& channel : anim.channels) {
            int node = channel.target_node;
            if (node < 0 || node >= n) continue;
            const auto& sampler = anim.samplers[channel.sampler];
            const std::vector<float>& times = ao.samplers[channel.sampler].input;
            if (times.empty()) continue;

            const tinygltf::Accessor& outA = model.accessors[sampler.output];
            const tinygltf::BufferView& outV = model.bufferViews[outA.bufferView];
            const tinygltf::Buffer& outB = model.buffers[outV.buffer];
            const unsigned char* outPtr = &outB.data[outV.byteOffset + outA.byteOffset];

            float tt = glm::clamp(clipTime, times.front(), times.back());
            int k0 = 0, k1 = 0;
            float t = 0.0f;
            if (times.size() > 1) {
                k0 = glm::clamp(findKeyframeIndex(times, tt), 0, (int)times.size() - 2);
                k1 = k0 + 1;
                t = glm::clamp((tt - times[k0]) / (times[k1] - times[k0]), 0.0f, 1.0f);
            }
            if (sampler.interpolation == "STEP") t = 0.0f;

            if (channel.target_path == "translation") {
                glm::vec3 a, b;
                memcpy(&a, outPtr + k0 * 3 * sizeof(float), 3 * sizeof(float));
                memcpy(&b, outPtr + k1 * 3 * sizeof(float), 3 * sizeof(float));
                pose.t[node] = glm::mix(a, b, t);
            } else if (channel.target_path == "rotation") {
                glm::quat a, b;   // glTF (x,y,z,w) has the same memory layout as glm::quat
                memcpy(&a, outPtr + k0 * 4 * sizeof(float), 4 * sizeof(float));
                memcpy(&b, outPtr + k1 * 4 * sizeof(float), 4 * sizeof(float));
                pose.r[node] = glm::normalize(glm::slerp(a, b, t));
            } else if (channel.target_path == "scale") {
                glm::vec3 a, b;
                memcpy(&a, outPtr + k0 * 3 * sizeof(float), 3 * sizeof(float));
                memcpy(&b, outPtr + k1 * 3 * sizeof(float), 3 * sizeof(float));
                pose.s[node] = glm::mix(a, b, t);
            }
        }
    }

    // The clip is a jog along a circle. To drive the bot ourselves we must remove what the hips do for that:
    //  1. the heading (hips rotate ~10 deg/s around the vertical axis), so the bot always faces +Z in rig space
    //  2. the horizontal root motion
    //  3. the clip's hip HEIGHT is authored ~2x higher than the rest skeleton, which would float the bot 33 units
    //     above the ground. We keep only the up/down bob around the rest height.
    void makeInPlace(Pose& p) const {
        const int h = hipsNode;
        glm::vec3 fwd = p.r[h] * glm::vec3(0.0f, 0.0f, 1.0f);
        float heading = std::atan2(fwd.x, fwd.z);
        p.r[h] = glm::normalize(glm::angleAxis(-heading, glm::vec3(0.0f, 1.0f, 0.0f)) * p.r[h]);

        float bob = (p.t[h].y - hipsMeanY) * kAnimToRig;
        p.t[h] = glm::vec3(restPose.t[h].x, restPose.t[h].y + bob, restPose.t[h].z);
    }

    static Pose blend(const Pose& a, const Pose& b, float w) {
        Pose o = a;
        for (size_t i = 0; i < a.t.size(); ++i) {
            o.t[i] = glm::mix(a.t[i], b.t[i], w);
            o.s[i] = glm::mix(a.s[i], b.s[i], w);
            o.r[i] = glm::normalize(glm::slerp(a.r[i], b.r[i], w));
        }
        return o;
    }

    void buildNodeTransforms(const Pose& p) {
        for (size_t i = 0; i < p.t.size(); ++i) {
            glm::mat4 m = glm::translate(glm::mat4(1.0f), p.t[i]);
            m *= glm::mat4_cast(p.r[i]);
            m = glm::scale(m, p.s[i]);
            nodeTransforms[i] = m;
        }
    }

    void updateSkinning(const std::vector<glm::mat4>& nodeTf) {
        const tinygltf::Skin& skin = model.skins[0];
        SkinObject& so = skinObjects[0];
        std::vector<glm::mat4> global(model.nodes.size(), glm::mat4(1.0f));
        computeGlobalNodeTransform(model, nodeTf, skin.joints[0], glm::mat4(1.0f), global);
        for (size_t j = 0; j < skin.joints.size(); j++) {
            so.globalJointTransforms[j] = global[skin.joints[j]];
            so.jointMatrices[j] = so.globalJointTransforms[j] * so.inverseBindMatrices[j];
        }
    }

    // loopPhase: seconds into the 3 s stride loop.  blendToJog: 0 = standing, 1 = jogging.
    void setPose(float loopPhase, float blendToJog) {
        if (model.animations.empty() || skinObjects.empty()) return;
        loopPhase = std::fmod(loopPhase, kLoopLength);
        if (loopPhase < 0.0f) loopPhase += kLoopLength;

        Pose jog;
        samplePose(kLoopStart + loopPhase, jog);
        makeInPlace(jog);

        currentBlend = glm::clamp(blendToJog, 0.0f, 1.0f);
        Pose p = (currentBlend >= 0.999f) ? jog : blend(idlePose, jog, currentBlend);
        buildNodeTransforms(p);
        updateSkinning(nodeTransforms);
    }

    // The standing pose: relaxed arms/spine taken from the instant the feet pass each other,
    // with the legs reset to the straight bind-pose legs.
    void buildIdlePose() {
        samplePose(kIdleClipTime, idlePose);
        makeInPlace(idlePose);
        idlePose.t[hipsNode] = restPose.t[hipsNode];       // no bob
        for (size_t i = 0; i < model.nodes.size(); ++i) {
            const std::string& nm = model.nodes[i].name;
            if (nm.find("Leg") != std::string::npos || nm.find("Foot") != std::string::npos || nm.find("ToeBase") != std::string::npos)
                idlePose.r[i] = restPose.r[i];
        }
    }

    // Model matrix: feet on the ground at 'pos', facing 'heading' (radians, 0 = +Z, positive turns towards +X)
    glm::mat4 modelMatrix(const glm::vec3& pos, float heading) const {
        float lift = kLiftJog * currentBlend + kLiftIdle * (1.0f - currentBlend);   // rig units
        glm::mat4 m = glm::translate(glm::mat4(1.0f), pos);
        m = glm::rotate(m, heading, glm::vec3(0.0f, 1.0f, 0.0f));
        m = glm::scale(m, glm::vec3(kScale));
        m = glm::translate(m, glm::vec3(0.0f, -lift, 0.0f));
        return m;
    }


    // ---- Proxy geometry for the ray tracer ---------------------------------------------------------
    // The skinned mesh cannot be traced directly, so the bot is approximated by 14 capsules (a segment swept by a sphere)
    // between joints plus a head sphere. Radii (rig units) were fitted to the real skinned vertices: each vertex was
    // assigned to the bone it is skinned to, and the radius is the 90th percentile of its distance to that bone's segment.
    // Over a stride cycle the capsules cover ~94% of the vertices and their surface stays within ~0.9 units
    // (median) of the true mesh, which is plenty for a reflection.
    struct CapsuleDef { int jointA, jointB; float radius; };
    static constexpr int kNumBodyCapsules = 14;
    static constexpr CapsuleDef kBodyCapsules[kNumBodyCapsules] = {
        { 0, 11, 6.40f},                                       // torso: hips -> neck
        {11, 12, 2.24f},                                       // neck
        { 1,  2, 3.81f}, { 2,  3, 2.45f}, { 3,  4, 2.28f},     // left thigh, shin, foot
        { 5,  6, 3.83f}, { 6,  7, 2.46f}, { 7,  8, 2.28f},     // right thigh, shin, foot
        {14, 15, 2.14f}, {15, 16, 1.86f}, {16, 18, 3.30f},     // left upper arm, forearm, hand
        {20, 21, 2.14f}, {21, 22, 1.86f}, {22, 24, 3.30f},     // right upper arm, forearm, hand
    };
    static constexpr int   kHeadJoint  = 12;
    static constexpr float kHeadLocal[3] = {-0.05f, 1.36f, 2.15f};   // head centre, in the head joint's space
    static constexpr float kHeadRadius = 4.43f;

    // World-space capsules for the current pose. A.xyz/B.xyz = segment ends, A.w = radius (world units).
    void getCapsules(const glm::mat4& modelM, std::vector<glm::vec4>& A, std::vector<glm::vec4>& B) const {
        A.clear(); B.clear();
        if (skinObjects.empty()) return;
        const std::vector<glm::mat4>& gj = skinObjects[0].globalJointTransforms;   // joint -> rig space (current pose)
        for (const CapsuleDef& c : kBodyCapsules) {
            glm::vec3 pa = glm::vec3(modelM * gj[c.jointA][3]);                      // column 3 = the joint's position
            glm::vec3 pb = glm::vec3(modelM * gj[c.jointB][3]);
            A.push_back(glm::vec4(pa, c.radius * kScale));
            B.push_back(glm::vec4(pb, 0.0f));
        }
        glm::vec3 head = glm::vec3(modelM * gj[kHeadJoint] * glm::vec4(kHeadLocal[0], kHeadLocal[1], kHeadLocal[2], 1.0f));
        A.push_back(glm::vec4(head, kHeadRadius * kScale));
        B.push_back(glm::vec4(head, 0.0f));
    }

    // =============================================================================================
    //  Loading and GL buffers (Lab 4, plus per-material colour)
    // =============================================================================================
    bool loadModel(tinygltf::Model& m, const char* filename) {
        tinygltf::TinyGLTF loader;
        std::string err, warn;
        bool res = loader.LoadASCIIFromFile(&m, &err, &warn, filename);
        if (!warn.empty()) std::cout << "WARN: " << warn << std::endl;
        if (!err.empty())  std::cout << "ERR: " << err << std::endl;
        if (!res) std::cout << "Failed to load glTF: " << filename << std::endl;
        else      std::cout << "Loaded glTF: " << filename << std::endl;
        return res;
    }

    void bindMesh(std::vector<PrimitiveObject>& prims, tinygltf::Model& m, tinygltf::Mesh& mesh) {
        std::map<int, GLuint> vbos;
        for (size_t i = 0; i < m.bufferViews.size(); ++i) {
            const tinygltf::BufferView& bv = m.bufferViews[i];
            if (bv.target == 0) continue;   // the inverse-bind-matrix data: not a GL buffer
            const tinygltf::Buffer& buffer = m.buffers[bv.buffer];
            GLuint vbo;
            glGenBuffers(1, &vbo);
            glBindBuffer(bv.target, vbo);
            glBufferData(bv.target, bv.byteLength, &buffer.data.at(0) + bv.byteOffset, GL_STATIC_DRAW);
            vbos[(int)i] = vbo;
        }

        for (size_t i = 0; i < mesh.primitives.size(); ++i) {
            tinygltf::Primitive primitive = mesh.primitives[i];
            GLuint vao;
            glGenVertexArrays(1, &vao);
            glBindVertexArray(vao);

            for (auto& attrib : primitive.attributes) {
                tinygltf::Accessor accessor = m.accessors[attrib.second];
                int byteStride = accessor.ByteStride(m.bufferViews[accessor.bufferView]);
                glBindBuffer(GL_ARRAY_BUFFER, vbos[accessor.bufferView]);
                int size = (accessor.type != TINYGLTF_TYPE_SCALAR) ? accessor.type : 1;

                int vaa = -1;
                if (attrib.first == "POSITION")   vaa = 0;
                if (attrib.first == "NORMAL")     vaa = 1;
                if (attrib.first == "TEXCOORD_0") vaa = 2;
                if (attrib.first == "JOINTS_0")   vaa = 3;
                if (attrib.first == "WEIGHTS_0")  vaa = 4;
                if (vaa > -1) {
                    glEnableVertexAttribArray(vaa);
                    glVertexAttribPointer(vaa, size, accessor.componentType, accessor.normalized ? GL_TRUE : GL_FALSE,
                                          byteStride, BUFFER_OFFSET(accessor.byteOffset));
                }
            }

            PrimitiveObject po;
            po.vao = vao;
            po.vbos = vbos;
            // glTF material colour (the lab ignored materials). The joints are the glowing parts.
            if (primitive.material >= 0 && primitive.material < (int)m.materials.size()) {
                const tinygltf::Material& mat = m.materials[primitive.material];
                const auto& c = mat.pbrMetallicRoughness.baseColorFactor;
                if (c.size() >= 3) po.baseColor = glm::vec3((float)c[0], (float)c[1], (float)c[2]);
                if (mat.name.find("Joints") != std::string::npos) po.glow = 1.0f;
            }
            prims.push_back(po);
            glBindVertexArray(0);
        }
    }

    void bindModelNodes(std::vector<PrimitiveObject>& prims, tinygltf::Model& m, tinygltf::Node& node) {
        if ((node.mesh >= 0) && (node.mesh < (int)m.meshes.size())) bindMesh(prims, m, m.meshes[node.mesh]);
        for (size_t i = 0; i < node.children.size(); i++) bindModelNodes(prims, m, m.nodes[node.children[i]]);
    }

    std::vector<PrimitiveObject> bindModel(tinygltf::Model& m) {
        std::vector<PrimitiveObject> prims;
        const tinygltf::Scene& scene = m.scenes[m.defaultScene];
        for (size_t i = 0; i < scene.nodes.size(); ++i) bindModelNodes(prims, m, m.nodes[scene.nodes[i]]);
        return prims;
    }

    void drawMesh(tinygltf::Model& m, tinygltf::Mesh& mesh) {
        for (size_t i = 0; i < mesh.primitives.size(); ++i) {
            const PrimitiveObject& po = primitiveObjects[i];
            if (!depthPass) {
                glUniform3fv(uBaseColor, 1, &po.baseColor[0]);
                glUniform1f(uGlow, po.glow);
            }
            glBindVertexArray(po.vao);
            tinygltf::Primitive primitive = mesh.primitives[i];
            tinygltf::Accessor indexAccessor = m.accessors[primitive.indices];
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, po.vbos.at(indexAccessor.bufferView));
            glDrawElements(primitive.mode, (GLsizei)indexAccessor.count, indexAccessor.componentType,
                           BUFFER_OFFSET(indexAccessor.byteOffset));
            glBindVertexArray(0);
        }
    }

    void drawModelNodes(tinygltf::Model& m, tinygltf::Node& node) {
        if ((node.mesh >= 0) && (node.mesh < (int)m.meshes.size())) drawMesh(m, m.meshes[node.mesh]);
        for (size_t i = 0; i < node.children.size(); i++) drawModelNodes(m, m.nodes[node.children[i]]);
    }

    void drawModel() {
        const tinygltf::Scene& scene = model.scenes[model.defaultScene];
        for (size_t i = 0; i < scene.nodes.size(); ++i) drawModelNodes(model, model.nodes[scene.nodes[i]]);
    }

    // =============================================================================================
    //  Public interface
    // =============================================================================================
    bool initialize(const std::string& gltfPath, const std::string& vert, const std::string& frag,
                    const std::string& depthVert, const std::string& depthFrag) {
        if (!loadModel(model, gltfPath.c_str())) return false;
        if (model.skins.empty() || model.animations.empty()) {
            std::cerr << "bot.gltf needs a skin and at least one animation\n";
            return false;
        }

        primitiveObjects = bindModel(model);
        skinObjects = prepareSkinning(model);
        animationObjects = prepareAnimation(model);

        restPose = makeRestPose();
        nodeTransforms.assign(model.nodes.size(), glm::mat4(1.0f));
        hipsNode = model.skins[0].joints[0];

        // Mean hip height over the whole clip (so that only the bob remains after makeInPlace)
        const tinygltf::Animation& anim = model.animations[0];
        for (const auto& ch : anim.channels) {
            if (ch.target_node == hipsNode && ch.target_path == "translation") {
                const auto& out = animationObjects[0].samplers[ch.sampler].output;
                double sum = 0.0;
                for (const auto& v : out) sum += v.y;
                hipsMeanY = out.empty() ? restPose.t[hipsNode].y : (float)(sum / out.size());
            }
        }
        buildIdlePose();
        setPose(0.0f, 0.0f);

        programID = LoadShadersFromFile(vert.c_str(), frag.c_str());
        depthProgramID = LoadShadersFromFile(depthVert.c_str(), depthFrag.c_str());
        if (!programID || !depthProgramID) { std::cerr << "Failed to load bot shaders.\n"; return false; }

        uModel = glGetUniformLocation(programID, "model");
        uView = glGetUniformLocation(programID, "view");
        uProj = glGetUniformLocation(programID, "projection");
        uLightSpace = glGetUniformLocation(programID, "lightSpaceMatrix");
        uJoints = glGetUniformLocation(programID, "jointMatrices");
        uCamPos = glGetUniformLocation(programID, "cameraPos");
        uLightDir = glGetUniformLocation(programID, "lightDir");
        uLightColor = glGetUniformLocation(programID, "lightColor");
        uFogColor = glGetUniformLocation(programID, "fogColor");
        uFogDensity = glGetUniformLocation(programID, "fogDensity");
        uShadowMap = glGetUniformLocation(programID, "shadowMap");
        uBaseColor = glGetUniformLocation(programID, "baseColor");
        uGlow = glGetUniformLocation(programID, "glow");

        dModel = glGetUniformLocation(depthProgramID, "model");
        dLightSpace = glGetUniformLocation(depthProgramID, "lightSpaceMatrix");
        dJoints = glGetUniformLocation(depthProgramID, "jointMatrices");
        return true;
    }

    void uploadJoints(GLint location) {
        const std::vector<glm::mat4>& jm = skinObjects[0].jointMatrices;
        glUniformMatrix4fv(location, (GLsizei)jm.size(), GL_FALSE, glm::value_ptr(jm[0]));
    }

    // Shadow pass: depth only, skinned
    void renderDepth(const glm::mat4& modelM, const glm::mat4& lightSpace) {
        glUseProgram(depthProgramID);
        glUniformMatrix4fv(dModel, 1, GL_FALSE, &modelM[0][0]);
        glUniformMatrix4fv(dLightSpace, 1, GL_FALSE, &lightSpace[0][0]);
        uploadJoints(dJoints);
        depthPass = true;
        drawModel();
        depthPass = false;
    }

    // Main pass: lit by the moon, shadowed, fogged
    void render(const glm::mat4& modelM, const SceneLighting& L) {
        glUseProgram(programID);
        glUniformMatrix4fv(uModel, 1, GL_FALSE, &modelM[0][0]);
        glUniformMatrix4fv(uView, 1, GL_FALSE, &L.view[0][0]);
        glUniformMatrix4fv(uProj, 1, GL_FALSE, &L.projection[0][0]);
        glUniformMatrix4fv(uLightSpace, 1, GL_FALSE, &L.lightSpace[0][0]);
        glUniform3fv(uCamPos, 1, &L.cameraPos[0]);
        glUniform3fv(uLightDir, 1, &L.lightDir[0]);
        glUniform3fv(uLightColor, 1, &L.lightColor[0]);
        glUniform3fv(uFogColor, 1, &L.fogColor[0]);
        glUniform1f(uFogDensity, L.fogDensity);
        uploadJoints(uJoints);

        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, L.shadowMap);
        glUniform1i(uShadowMap, 1);

        drawModel();
    }

    void cleanup() {
        glDeleteProgram(programID);
        glDeleteProgram(depthProgramID);
    }
};
