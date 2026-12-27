#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <render/shader.h>
#include "ShaderUtil.h"
#include "CityChunk.h"
#include <random>
#include <cstdio>
#include <cmath>

static GLuint makeTex(int w, int h, const float* data) {
    GLuint t; glGenTextures(1, &t); glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, w, h, 0, GL_RGBA, GL_FLOAT, data);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    return t;
}
int main() {
    glfwInit(); glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3); glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE); glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow* w = glfwCreateWindow(64, 64, "t", nullptr, nullptr); glfwMakeContextCurrent(w); gladLoadGL(glfwGetProcAddress);
    GLuint prog = loadProgramWithIncludes(findFile("shaders/fullscreen.vert"), "/home/claude/testfiles/test_trace.frag");
    if (!prog) { printf("shader failed\n"); return 2; }
    GLuint vao; glGenVertexArrays(1, &vao); glBindVertexArray(vao);

    CityManager city; city.updateChunks(glm::vec3(0.0f));   // chunks -3..3 around the origin (no GL needed)
    std::vector<const BuildingInstance*> all;
    for (auto& kv : city.chunks) for (auto& b : kv.second.buildings) all.push_back(&b);
    printf("CPU city: %zu chunks, %zu buildings\n", city.chunks.size(), all.size());

    auto run = [&](int W, int H, const std::vector<float>& in0, const std::vector<float>& in1, int mode, std::vector<float>& out0, std::vector<float>& out1) {
        GLuint t0 = makeTex(W, H, in0.data()), t1 = makeTex(W, H, in1.empty() ? in0.data() : in1.data());
        GLuint o[2]; for (int i = 0; i < 2; ++i) o[i] = makeTex(W, H, nullptr);
        GLuint fbo; glGenFramebuffers(1, &fbo); glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, o[0], 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, o[1], 0);
        GLenum bufs[2] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1}; glDrawBuffers(2, bufs);
        glViewport(0, 0, W, H); glUseProgram(prog);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, t0); glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, t1);
        glUniform1i(glGetUniformLocation(prog, "uIn0"), 0); glUniform1i(glGetUniformLocation(prog, "uIn1"), 1); glUniform1i(glGetUniformLocation(prog, "uMode"), mode);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        out0.resize(W * H * 4); out1.resize(W * H * 4);
        glReadBuffer(GL_COLOR_ATTACHMENT0); glReadPixels(0, 0, W, H, GL_RGBA, GL_FLOAT, out0.data());
        glReadBuffer(GL_COLOR_ATTACHMENT1); glReadPixels(0, 0, W, H, GL_RGBA, GL_FLOAT, out1.data());
    };

    // ---------- Test A: the building in every cell of the loaded region ----------
    const int c0 = -9, c1 = 11, NC = c1 - c0 + 1;
    std::vector<float> in(NC * NC * 4, 0.0f), o0, o1;
    for (int z = 0; z < NC; ++z) for (int x = 0; x < NC; ++x) { in[(z * NC + x) * 4 + 0] = float(c0 + x); in[(z * NC + x) * 4 + 1] = float(c0 + z); }
    run(NC, NC, in, {}, 0, o0, o1);
    int badA = 0, existing = 0;
    for (int z = 0; z < NC; ++z) for (int x = 0; x < NC; ++x) {
        int cx = c0 + x, cz = c0 + z; const BuildingInstance* b = nullptr;
        for (auto* p : all) if ((int)std::floor(p->center.x / 40.0f) == cx && (int)std::floor(p->center.z / 40.0f) == cz) b = p;
        const float* a = &o0[(z * NC + x) * 4]; const float* h = &o1[(z * NC + x) * 4];
        bool gpuHas = a[0] > 0.5f; if (b) ++existing;
        bool ok = (gpuHas == (b != nullptr));
        if (ok && b) ok = std::abs(a[1] - b->center.x) < 1e-3f && std::abs(a[2] - b->center.y) < 1e-3f && std::abs(a[3] - b->center.z) < 1e-3f
                       && std::abs(h[0] - b->halfExtents.x) < 1e-3f && std::abs(h[1] - b->halfExtents.y) < 1e-3f && std::abs(h[2] - b->halfExtents.z) < 1e-3f
                       && int(h[3]) == b->texLayer && ((h[3] - std::floor(h[3])) > 0.25f) == b->isGlass;
        if (!ok) { if (badA < 5) printf("  cell (%d,%d) MISMATCH gpuHas=%d cpuHas=%d\n", cx, cz, gpuHas, b != nullptr); ++badA; }
    }
    printf("Test A (hash/building port): %d cells, %d with buildings, %d mismatches\n", NC * NC, existing, badA);

    // ---------- Test B: 30000 random rays vs brute force over every building ----------
    const int W = 200, H = 150, NR = W * H;
    std::mt19937 rng(42); std::uniform_real_distribution<float> U(0.0f, 1.0f);
    std::vector<float> ro(NR * 4), rd(NR * 4);
    for (int i = 0; i < NR; ++i) {
        glm::vec3 o(-30 + 60 * U(rng), 0.5f + 60 * U(rng), -30 + 60 * U(rng));
        glm::vec3 d(U(rng) * 2 - 1, (U(rng) * 2 - 1) * (i % 3 == 0 ? 1.0f : 0.35f), U(rng) * 2 - 1); d = glm::normalize(d);
        if (i % 50 == 0) d = glm::normalize(glm::vec3(d.x, 0.0f, d.z));         // exactly horizontal rays
        if (i % 97 == 0) d = glm::vec3(1, 0, 0);                                 // axis aligned: zero components
        ro[i * 4 + 0] = o.x; ro[i * 4 + 1] = o.y; ro[i * 4 + 2] = o.z; ro[i * 4 + 3] = 300.0f;
        rd[i * 4 + 0] = d.x; rd[i * 4 + 1] = d.y; rd[i * 4 + 2] = d.z; rd[i * 4 + 3] = 0.0f;
    }
    run(W, H, ro, rd, 1, o0, o1);
    int hitsCpu = 0, badB = 0;
    for (int i = 0; i < NR; ++i) {
        glm::vec3 o(ro[i*4], ro[i*4+1], ro[i*4+2]), d(rd[i*4], rd[i*4+1], rd[i*4+2]);
        glm::vec3 sd = d; for (int k = 0; k < 3; ++k) if (std::abs(sd[k]) < 1e-7f) sd[k] = 1e-7f; glm::vec3 inv = 1.0f / sd;
        float best = 300.0f; glm::vec3 bn(0.0f); bool hit = false;
        for (auto* b : all) {
            glm::vec3 t1 = (b->aabbMin - o) * inv, t2 = (b->aabbMax - o) * inv; glm::vec3 tn = glm::min(t1, t2), tf = glm::max(t1, t2);
            float tN = std::max(std::max(tn.x, tn.y), tn.z), tF = std::min(std::min(tf.x, tf.y), tf.z);
            if (tF >= tN && tN > 1e-4f && tN < best) { best = tN; hit = true;
                if (tn.x >= tn.y && tn.x >= tn.z) bn = glm::vec3(-(sd.x > 0 ? 1.f : -1.f), 0, 0); else if (tn.y >= tn.z) bn = glm::vec3(0, -(sd.y > 0 ? 1.f : -1.f), 0); else bn = glm::vec3(0, 0, -(sd.z > 0 ? 1.f : -1.f)); }
        }
        if (hit) ++hitsCpu;
        bool gpuHit = o0[i * 4] > 0.5f; float gt = o0[i * 4 + 1];
        bool ok = (gpuHit == hit);
        if (ok && hit) ok = std::abs(gt - best) < 2e-3f * std::max(1.0f, best) && glm::length(glm::vec3(o1[i*4], o1[i*4+1], o1[i*4+2]) - bn) < 1e-3f;
        if (!ok) { if (badB < 6) printf("  ray %d MISMATCH cpu(hit=%d t=%.3f) gpu(hit=%d t=%.3f)\n", i, hit, best, gpuHit, gt); ++badB; }
    }
    printf("Test B (ray traversal): %d rays, %d hit a building, %d mismatches\n", NR, hitsCpu, badB);
    return (badA || badB) ? 1 : 0;
}
