#pragma once
// ---------------------------------------------------------------------------
// PostProcess: everything that happens between "the scene is drawn" and "pixels reach the screen".
//
//   1. The scene is rendered into a 16-bit float framebuffer (so colours can be brighter than 1.0).
//   2. SSAO: the scene pass also writes view-space normals (second render target). From depth + normals
//      the occlusion pass estimates how hidden each pixel is, a depth-aware blur removes the noise, and the
//      composite darkens the scene by that amount (crevices, building bases, under the bot).
//   2b. Ray-traced reflections (rt_reflect.frag): for every mirror-like pixel one ray is traced through the city, the bot and
//      the sky, and its light is added to the HDR scene before bloom, so reflected windows glow too.
//   2c. Moonlight: the scene pass stores the moon's light separately (unshadowed). rt_shadow.frag traces 16 rays per pixel to the
//      moon treated as an area light -> soft shadow visibility, blurred, then moon_resolve.frag adds moonlight * visibility.
//   3. Bloom: bright parts are extracted and blurred with a chain of progressively smaller textures.
//        down:  scene -> level 0 (half res, thresholded) -> level 1 -> ... -> level N-1   (13-tap filter)
//        up:    level N-1 -> level N-2 -> ... -> level 0, each step ADDED onto the larger level (tent filter)
//      Small levels give wide, soft glow; large levels give tight glow; their sum looks like real light scatter.
//      (Technique: Jimenez, "Next Generation Post Processing in Call of Duty: Advanced Warfare", SIGGRAPH 2014.)
//   4. Composite: scene * AO + bloom -> exposure -> filmic tone mapping -> gamma -> default framebuffer.
//
// The depth buffer is a texture (sceneDepth) so that screen-space ambient occlusion can read it later.
// ---------------------------------------------------------------------------
#include <glad/gl.h>
#include <glm/glm.hpp>
#include <render/shader.h>
#include "ShaderUtil.h"

#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <string>
#include <vector>

struct PostProcess {
    // ---- settings, changed at runtime from main.cpp ----
    bool  bloomEnabled   = true;
    float exposure       = 1.0f;
    float bloomThreshold = 1.0f;    // HDR brightness above which pixels start to glow
    float bloomKnee      = 0.6f;    // softness of the threshold
    float bloomIntensity = 0.18f;
    float bloomRadius    = 1.0f;

    // ---- ray-traced reflections ----
    bool rtEnabled = true;
    struct RTParams {
        glm::mat4 view = glm::mat4(1.0f);
        glm::vec3 camPos = glm::vec3(0.0f), lightDir = glm::vec3(0, 1, 0), lightColor = glm::vec3(1.0f), fogColor = glm::vec3(0.0f);
        float     fogDensity = 0.0f;
        int       facadeStyle = 0;
        GLuint    facadeArray = 0;
        std::vector<glm::vec4> capA, capB;      // the bot as capsules (world space)
        glm::vec4 botBound = glm::vec4(0.0f);   // sphere (xyz, radius) around the whole bot, for cheap rejection
        std::vector<glm::vec4> boxC, boxH, boxCol;   // the nearest cars as boxes (see Traffic::rtBoxes)
    } rt;

    // ---- ray-traced soft shadows ----
    bool  rtShadowsEnabled = true;     // false = use the shadow map instead
    float lightTan         = 0.0384f;  // tan(2.2 degrees): angular radius of the moon's disc, bigger = softer shadows
    bool  shadowDebug      = false;    // show only the soft-shadow visibility buffer
    float rtGpuMs          = 0.0f;     // GPU time of all ray tracing passes, measured with timer queries (last completed frame)

    // ---- SSAO ----
    bool  ssaoEnabled = true;
    bool  aoDebug     = false;     // show only the occlusion buffer
    float aoRadius    = 4.0f;      // world units: how far from a surface occluders are searched for
    float aoBias      = 0.10f;     // world units
    float aoPower     = 3.0f;      // contrast

    static constexpr int kMaxLevels = 7;
    static constexpr int kKernel    = 16;

    int    width = 0, height = 0, levels = 0;
    GLuint sceneFBO = 0, sceneColor = 0, sceneDepth = 0, sceneNormal = 0;
    GLuint sceneMoon = 0;                    // third colour target: unshadowed moonlight (rgb) + shadow-map visibility (a)
    GLuint shTex[2] = {}, shFBO[2] = {};     // [0] raw ray-traced shadow visibility, [1] blurred
    GLuint timerQuery[2] = {}; bool timerValid[2] = {false, false}; int timerIdx = 0;
    GLuint rtFBO = 0;                        // draws into sceneColor only (additive), so depth/normal can be sampled safely
    GLuint aoTex[2] = {}, aoFBO[2] = {};     // [0] raw SSAO, [1] blurred
    GLuint noiseTex = 0;
    glm::vec3 kernel[kKernel];
    GLuint bloomTex[kMaxLevels] = {}, bloomFBO[kMaxLevels] = {};
    int    levelW[kMaxLevels] = {}, levelH[kMaxLevels] = {};

    GLuint vao = 0;   // empty VAO: the fullscreen triangle has no vertex data
    GLuint progDown = 0, progUp = 0, progComposite = 0, progSSAO = 0, progBlur = 0, progRT = 0, progRTShadow = 0, progMoon = 0;

    bool initialize(const std::string& fullscreenVert, const std::string& downFrag,
                    const std::string& upFrag, const std::string& compositeFrag,
                    const std::string& ssaoFrag, const std::string& blurFrag,
                    const std::string& rtFrag, const std::string& rtShadowFrag, const std::string& moonFrag) {
        progDown      = LoadShadersFromFile(fullscreenVert.c_str(), downFrag.c_str());
        progUp        = LoadShadersFromFile(fullscreenVert.c_str(), upFrag.c_str());
        progComposite = LoadShadersFromFile(fullscreenVert.c_str(), compositeFrag.c_str());
        progSSAO      = LoadShadersFromFile(fullscreenVert.c_str(), ssaoFrag.c_str());
        progBlur      = LoadShadersFromFile(fullscreenVert.c_str(), blurFrag.c_str());
        progRT        = loadProgramWithIncludes(fullscreenVert, rtFrag);     // rt_reflect.frag uses #include
        progRTShadow  = loadProgramWithIncludes(fullscreenVert, rtShadowFrag);
        progMoon      = LoadShadersFromFile(fullscreenVert.c_str(), moonFrag.c_str());
        if (!progDown || !progUp || !progComposite || !progSSAO || !progBlur || !progRT || !progRTShadow || !progMoon) {
            std::cerr << "Failed to load post-processing shaders\n";
            return false;
        }
        glGenVertexArrays(1, &vao);
        glGenQueries(2, timerQuery);
        buildKernelAndNoise();
        return true;
    }

    // 16 random points in the unit hemisphere (z up), pushed towards the centre so that nearby occluders count more,
    // and a 4x4 texture of random rotation vectors that turns the banding of a fixed kernel into fine noise.
    void buildKernelAndNoise() {
        std::mt19937 rng(1234);                       // fixed seed: the same look on every run
        std::uniform_real_distribution<float> U(0.0f, 1.0f);
        for (int i = 0; i < kKernel; ++i) {
            glm::vec3 v(U(rng) * 2.0f - 1.0f, U(rng) * 2.0f - 1.0f, U(rng));   // hemisphere: z >= 0
            v = glm::normalize(v) * U(rng);
            float t = float(i) / float(kKernel);
            v *= 0.1f + 0.9f * t * t;                 // most samples close to the surface
            kernel[i] = v;
        }
        std::vector<float> noise(4 * 4 * 4);
        for (int i = 0; i < 16; ++i) {
            noise[i * 4 + 0] = U(rng) * 2.0f - 1.0f;
            noise[i * 4 + 1] = U(rng) * 2.0f - 1.0f;
            noise[i * 4 + 2] = 0.0f;
            noise[i * 4 + 3] = 0.0f;
        }
        glGenTextures(1, &noiseTex);
        glBindTexture(GL_TEXTURE_2D, noiseTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, 4, 4, 0, GL_RGBA, GL_FLOAT, noise.data());
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
        glBindTexture(GL_TEXTURE_2D, 0);
    }

    static GLuint makeTexture(int w, int h, GLint internalFormat, GLenum format, GLenum type, GLint filter) {
        GLuint t = 0;
        glGenTextures(1, &t);
        glBindTexture(GL_TEXTURE_2D, t);
        glTexImage2D(GL_TEXTURE_2D, 0, internalFormat, w, h, 0, format, type, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        return t;
    }

    static bool complete(const char* what) {
        GLenum s = glCheckFramebufferStatus(GL_FRAMEBUFFER);
        if (s != GL_FRAMEBUFFER_COMPLETE) {
            std::cerr << "Framebuffer '" << what << "' is incomplete (0x" << std::hex << s << std::dec << ")\n";
            return false;
        }
        return true;
    }

    void destroyTargets() {
        if (sceneFBO)   glDeleteFramebuffers(1, &sceneFBO);
        if (sceneColor) glDeleteTextures(1, &sceneColor);
        if (sceneDepth) glDeleteTextures(1, &sceneDepth);
        if (sceneNormal) glDeleteTextures(1, &sceneNormal);
        if (sceneMoon) glDeleteTextures(1, &sceneMoon);
        sceneMoon = 0;
        for (int i = 0; i < 2; ++i) {
            if (shFBO[i]) glDeleteFramebuffers(1, &shFBO[i]);
            if (shTex[i]) glDeleteTextures(1, &shTex[i]);
            shFBO[i] = shTex[i] = 0;
        }
        if (rtFBO) glDeleteFramebuffers(1, &rtFBO);
        sceneFBO = sceneColor = sceneDepth = sceneNormal = rtFBO = 0;
        for (int i = 0; i < 2; ++i) {
            if (aoFBO[i]) glDeleteFramebuffers(1, &aoFBO[i]);
            if (aoTex[i]) glDeleteTextures(1, &aoTex[i]);
            aoFBO[i] = aoTex[i] = 0;
        }
        for (int i = 0; i < levels; ++i) {
            glDeleteFramebuffers(1, &bloomFBO[i]);
            glDeleteTextures(1, &bloomTex[i]);
            bloomFBO[i] = bloomTex[i] = 0;
        }
        levels = 0;
    }

    // (Re)create all render targets for a window of w x h pixels. Does nothing if the size did not change.
    void resize(int w, int h) {
        if (w == width && h == height) return;
        destroyTargets();
        width = w; height = h;

        sceneColor = makeTexture(w, h, GL_RGBA16F, GL_RGBA, GL_FLOAT, GL_LINEAR);
        sceneDepth = makeTexture(w, h, GL_DEPTH_COMPONENT32F, GL_DEPTH_COMPONENT, GL_FLOAT, GL_NEAREST);
        glGenFramebuffers(1, &sceneFBO);
        glBindFramebuffer(GL_FRAMEBUFFER, sceneFBO);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, sceneColor, 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, sceneDepth, 0);
        // second colour target: view-space normals, written by the scene shaders (location = 1)
        sceneNormal = makeTexture(w, h, GL_RGBA16F, GL_RGBA, GL_FLOAT, GL_NEAREST);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, sceneNormal, 0);
        // third colour target: the moon's light, kept apart so shadows can be applied after the fact
        sceneMoon = makeTexture(w, h, GL_RGBA16F, GL_RGBA, GL_FLOAT, GL_NEAREST);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, GL_TEXTURE_2D, sceneMoon, 0);
        const GLenum sceneBuffers[3] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2 };
        glDrawBuffers(3, sceneBuffers);
        complete("scene");

        // soft-shadow visibility targets
        for (int i = 0; i < 2; ++i) {
            shTex[i] = makeTexture(w, h, GL_R8, GL_RED, GL_UNSIGNED_BYTE, GL_LINEAR);
            glGenFramebuffers(1, &shFBO[i]);
            glBindFramebuffer(GL_FRAMEBUFFER, shFBO[i]);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, shTex[i], 0);
            complete("shadow visibility");
        }

        // ray tracing target: the same colour texture, nothing else attached
        glGenFramebuffers(1, &rtFBO);
        glBindFramebuffer(GL_FRAMEBUFFER, rtFBO);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, sceneColor, 0);
        complete("raytrace");

        // SSAO targets: one channel is enough
        for (int i = 0; i < 2; ++i) {
            aoTex[i] = makeTexture(w, h, GL_R8, GL_RED, GL_UNSIGNED_BYTE, GL_LINEAR);
            glGenFramebuffers(1, &aoFBO[i]);
            glBindFramebuffer(GL_FRAMEBUFFER, aoFBO[i]);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, aoTex[i], 0);
            complete("ssao");
        }

        // Bloom chain: half resolution first, then halve until the level would get tiny
        int bw = std::max(1, w / 2), bh = std::max(1, h / 2);
        for (levels = 0; levels < kMaxLevels && bw >= 4 && bh >= 4; ++levels) {
            levelW[levels] = bw; levelH[levels] = bh;
            bloomTex[levels] = makeTexture(bw, bh, GL_RGBA16F, GL_RGBA, GL_FLOAT, GL_LINEAR);
            glGenFramebuffers(1, &bloomFBO[levels]);
            glBindFramebuffer(GL_FRAMEBUFFER, bloomFBO[levels]);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, bloomTex[levels], 0);
            complete("bloom level");
            bw = std::max(1, bw / 2); bh = std::max(1, bh / 2);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glBindTexture(GL_TEXTURE_2D, 0);
    }

    // Clears the three scene targets. glClear would paint the fog colour into the normal and moonlight buffers too.
    void clearScene(const glm::vec3& background) const {
        const float bg[4]   = { background.r, background.g, background.b, 1.0f };
        const float zero[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        const float one     = 1.0f;
        glDepthMask(GL_TRUE);
        glClearBufferfv(GL_COLOR, 0, bg);
        glClearBufferfv(GL_COLOR, 1, zero);
        glClearBufferfv(GL_COLOR, 2, zero);
        glClearBufferfv(GL_DEPTH, 0, &one);
    }

    // Everything drawn after this call goes into the HDR scene texture
    void bindScene() const {
        glBindFramebuffer(GL_FRAMEBUFFER, sceneFBO);
        glViewport(0, 0, width, height);
    }

    void drawFullscreen() const { glDrawArrays(GL_TRIANGLES, 0, 3); }

    // hands the cars (boxes) to a ray tracing shader that declares uBoxCount / uBoxC / uBoxH / uBoxCol
    void uploadCarBoxes(GLuint prog) const {
        const int n = (int)std::min<size_t>(24, std::min(rt.boxC.size(), std::min(rt.boxH.size(), rt.boxCol.size())));
        glUniform1i(glGetUniformLocation(prog, "uBoxCount"), n);
        if (n > 0) {
            glUniform4fv(glGetUniformLocation(prog, "uBoxC"), n, glm::value_ptr(rt.boxC[0]));
            glUniform4fv(glGetUniformLocation(prog, "uBoxH"), n, glm::value_ptr(rt.boxH[0]));
            glUniform4fv(glGetUniformLocation(prog, "uBoxCol"), n, glm::value_ptr(rt.boxCol[0]));
        }
    }

    // Bloom + tone mapping, written to the default framebuffer (the window)
    void present(int outW, int outH, const glm::mat4& proj) {
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);
        glBindVertexArray(vao);

        // GPU timing of everything the ray tracer does (reflections + shadows + resolve). The result of the previous
        // frame is read now so the CPU never waits for the GPU.
        const int prevIdx = 1 - timerIdx;
        if (timerValid[prevIdx]) {
            GLuint64 ns = 0;
            glGetQueryObjectui64v(timerQuery[prevIdx], GL_QUERY_RESULT, &ns);
            rtGpuMs = 0.9f * rtGpuMs + 0.1f * float(double(ns) * 1e-6);          // smoothed
        }
        glBeginQuery(GL_TIME_ELAPSED, timerQuery[timerIdx]);

        // ---- ray-traced reflections, added onto the HDR scene ----
        if (rtEnabled) {
            glBindFramebuffer(GL_FRAMEBUFFER, rtFBO);
            glViewport(0, 0, width, height);
            glUseProgram(progRT);
            glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, sceneDepth);
            glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, sceneNormal);
            glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D_ARRAY, rt.facadeArray);
            glUniform1i(glGetUniformLocation(progRT, "uDepth"), 0);
            glUniform1i(glGetUniformLocation(progRT, "uNormal"), 1);
            glUniform1i(glGetUniformLocation(progRT, "facadeArray"), 2);
            glUniform1i(glGetUniformLocation(progRT, "facadeStyle"), rt.facadeStyle);
            glUniformMatrix4fv(glGetUniformLocation(progRT, "uProj"), 1, GL_FALSE, glm::value_ptr(proj));
            glm::mat4 invView = glm::inverse(rt.view);
            glUniformMatrix4fv(glGetUniformLocation(progRT, "uInvView"), 1, GL_FALSE, glm::value_ptr(invView));
            glUniform3fv(glGetUniformLocation(progRT, "uCamPos"), 1, glm::value_ptr(rt.camPos));
            glUniform3fv(glGetUniformLocation(progRT, "lightDir"), 1, glm::value_ptr(rt.lightDir));
            glUniform3fv(glGetUniformLocation(progRT, "lightColor"), 1, glm::value_ptr(rt.lightColor));
            glUniform3fv(glGetUniformLocation(progRT, "fogColor"), 1, glm::value_ptr(rt.fogColor));
            glUniform1f(glGetUniformLocation(progRT, "fogDensity"), rt.fogDensity);
            const int nCaps = (int)std::min<size_t>(16, std::min(rt.capA.size(), rt.capB.size()));
            glUniform1i(glGetUniformLocation(progRT, "uCapCount"), nCaps);
            if (nCaps > 0) {
                glUniform4fv(glGetUniformLocation(progRT, "uCapA"), nCaps, glm::value_ptr(rt.capA[0]));
                glUniform4fv(glGetUniformLocation(progRT, "uCapB"), nCaps, glm::value_ptr(rt.capB[0]));
            }
            uploadCarBoxes(progRT);
            glEnable(GL_BLEND);
            glBlendFunc(GL_ONE, GL_ONE);          // reflection light is simply added to what the rasteriser drew
            drawFullscreen();
            glDisable(GL_BLEND);
        }

        // ---- moonlight: ray-traced soft shadow visibility (optional) ... ----
        if (rtShadowsEnabled) {
            glBindFramebuffer(GL_FRAMEBUFFER, shFBO[0]);
            glViewport(0, 0, width, height);
            glUseProgram(progRTShadow);
            glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, sceneDepth);
            glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, sceneNormal);
            glUniform1i(glGetUniformLocation(progRTShadow, "uDepth"), 0);
            glUniform1i(glGetUniformLocation(progRTShadow, "uNormal"), 1);
            glUniformMatrix4fv(glGetUniformLocation(progRTShadow, "uProj"), 1, GL_FALSE, glm::value_ptr(proj));
            glm::mat4 invView2 = glm::inverse(rt.view);
            glUniformMatrix4fv(glGetUniformLocation(progRTShadow, "uInvView"), 1, GL_FALSE, glm::value_ptr(invView2));
            glUniform3fv(glGetUniformLocation(progRTShadow, "lightDir"), 1, glm::value_ptr(rt.lightDir));
            glUniform1f(glGetUniformLocation(progRTShadow, "uLightTan"), lightTan);
            const int nCaps2 = (int)std::min<size_t>(16, std::min(rt.capA.size(), rt.capB.size()));
            glUniform1i(glGetUniformLocation(progRTShadow, "uCapCount"), nCaps2);
            glUniform4fv(glGetUniformLocation(progRTShadow, "uBotBound"), 1, glm::value_ptr(rt.botBound));
            if (nCaps2 > 0) {
                glUniform4fv(glGetUniformLocation(progRTShadow, "uCapA"), nCaps2, glm::value_ptr(rt.capA[0]));
                glUniform4fv(glGetUniformLocation(progRTShadow, "uCapB"), nCaps2, glm::value_ptr(rt.capB[0]));
            }
            uploadCarBoxes(progRTShadow);
            drawFullscreen();

            // 16 rays per pixel are noisy: depth-aware 4x4 blur (the same shader SSAO uses)
            glBindFramebuffer(GL_FRAMEBUFFER, shFBO[1]);
            glUseProgram(progBlur);
            glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, shTex[0]);
            glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, sceneDepth);
            glUniform1i(glGetUniformLocation(progBlur, "uAO"), 0);
            glUniform1i(glGetUniformLocation(progBlur, "uDepth"), 1);
            glUniform2f(glGetUniformLocation(progBlur, "uTexel"), 1.0f / width, 1.0f / height);
            glUniformMatrix4fv(glGetUniformLocation(progBlur, "uProj"), 1, GL_FALSE, glm::value_ptr(proj));
            drawFullscreen();
        }

        // ... then moonlight * visibility is added onto the scene (always: the scene buffer has no moonlight in it yet)
        {
            glBindFramebuffer(GL_FRAMEBUFFER, rtFBO);
            glViewport(0, 0, width, height);
            glUseProgram(progMoon);
            glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, sceneMoon);
            glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, rtShadowsEnabled ? shTex[1] : sceneMoon);
            glUniform1i(glGetUniformLocation(progMoon, "uMoon"), 0);
            glUniform1i(glGetUniformLocation(progMoon, "uVis"), 1);
            glUniform1i(glGetUniformLocation(progMoon, "uUseRT"), rtShadowsEnabled ? 1 : 0);
            glEnable(GL_BLEND);
            glBlendFunc(GL_ONE, GL_ONE);
            drawFullscreen();
            glDisable(GL_BLEND);
        }
        glEndQuery(GL_TIME_ELAPSED);
        timerValid[timerIdx] = true;
        timerIdx = 1 - timerIdx;

        // ---- SSAO: raw occlusion -> depth-aware blur ----
        const bool doAO = ssaoEnabled;
        if (doAO) {
            glBindFramebuffer(GL_FRAMEBUFFER, aoFBO[0]);
            glViewport(0, 0, width, height);
            glUseProgram(progSSAO);
            glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, sceneDepth);
            glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, sceneNormal);
            glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, noiseTex);
            glUniform1i(glGetUniformLocation(progSSAO, "uDepth"), 0);
            glUniform1i(glGetUniformLocation(progSSAO, "uNormal"), 1);
            glUniform1i(glGetUniformLocation(progSSAO, "uNoise"), 2);
            glUniform3fv(glGetUniformLocation(progSSAO, "uKernel"), kKernel, glm::value_ptr(kernel[0]));
            glUniformMatrix4fv(glGetUniformLocation(progSSAO, "uProj"), 1, GL_FALSE, glm::value_ptr(proj));
            glUniform2f(glGetUniformLocation(progSSAO, "uNoiseScale"), width / 4.0f, height / 4.0f);
            glUniform1f(glGetUniformLocation(progSSAO, "uRadius"), aoRadius);
            glUniform1f(glGetUniformLocation(progSSAO, "uBias"), aoBias);
            glUniform1f(glGetUniformLocation(progSSAO, "uPower"), aoPower);
            drawFullscreen();

            glBindFramebuffer(GL_FRAMEBUFFER, aoFBO[1]);
            glUseProgram(progBlur);
            glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, aoTex[0]);
            glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, sceneDepth);
            glUniform1i(glGetUniformLocation(progBlur, "uAO"), 0);
            glUniform1i(glGetUniformLocation(progBlur, "uDepth"), 1);
            glUniform2f(glGetUniformLocation(progBlur, "uTexel"), 1.0f / width, 1.0f / height);
            glUniformMatrix4fv(glGetUniformLocation(progBlur, "uProj"), 1, GL_FALSE, glm::value_ptr(proj));
            drawFullscreen();
        }

        const bool doBloom = bloomEnabled && levels > 0;
        if (doBloom) {
            // ---- downsample chain: scene -> level 0 -> level 1 -> ... ----
            glUseProgram(progDown);
            glUniform1i(glGetUniformLocation(progDown, "uSrc"), 0);
            glUniform1f(glGetUniformLocation(progDown, "uThreshold"), bloomThreshold);
            glUniform1f(glGetUniformLocation(progDown, "uKnee"), bloomKnee);
            GLint dTexel = glGetUniformLocation(progDown, "uTexel");
            GLint dFirst = glGetUniformLocation(progDown, "uFirst");
            glActiveTexture(GL_TEXTURE0);
            for (int i = 0; i < levels; ++i) {
                glBindFramebuffer(GL_FRAMEBUFFER, bloomFBO[i]);
                glViewport(0, 0, levelW[i], levelH[i]);
                GLuint src = (i == 0) ? sceneColor : bloomTex[i - 1];
                int sw = (i == 0) ? width : levelW[i - 1], sh = (i == 0) ? height : levelH[i - 1];
                glBindTexture(GL_TEXTURE_2D, src);
                glUniform2f(dTexel, 1.0f / sw, 1.0f / sh);
                glUniform1i(dFirst, i == 0 ? 1 : 0);
                drawFullscreen();
            }

            // ---- upsample chain: add each smaller level onto the next larger one ----
            glUseProgram(progUp);
            glUniform1i(glGetUniformLocation(progUp, "uSrc"), 0);
            glUniform1f(glGetUniformLocation(progUp, "uRadius"), bloomRadius);
            GLint uTexel = glGetUniformLocation(progUp, "uTexel");
            glEnable(GL_BLEND);
            glBlendFunc(GL_ONE, GL_ONE);
            for (int i = levels - 1; i >= 1; --i) {
                glBindFramebuffer(GL_FRAMEBUFFER, bloomFBO[i - 1]);
                glViewport(0, 0, levelW[i - 1], levelH[i - 1]);
                glBindTexture(GL_TEXTURE_2D, bloomTex[i]);
                glUniform2f(uTexel, 1.0f / levelW[i], 1.0f / levelH[i]);
                drawFullscreen();
            }
            glDisable(GL_BLEND);
        }

        // ---- composite to the window ----
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, outW, outH);
        glUseProgram(progComposite);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, sceneColor);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, doBloom ? bloomTex[0] : sceneColor);
        glActiveTexture(GL_TEXTURE3);
        glBindTexture(GL_TEXTURE_2D, rtShadowsEnabled ? shTex[1] : sceneColor);
        glUniform1i(glGetUniformLocation(progComposite, "uShadowVis"), 3);
        glUniform1i(glGetUniformLocation(progComposite, "uShadowDebug"), (rtShadowsEnabled && shadowDebug) ? 1 : 0);
        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_2D, doAO ? aoTex[1] : sceneColor);
        glUniform1i(glGetUniformLocation(progComposite, "uAO"), 2);
        glUniform1i(glGetUniformLocation(progComposite, "uAOOn"), doAO ? 1 : 0);
        glUniform1i(glGetUniformLocation(progComposite, "uAODebug"), (doAO && aoDebug) ? 1 : 0);
        glUniform1i(glGetUniformLocation(progComposite, "uScene"), 0);
        glUniform1i(glGetUniformLocation(progComposite, "uBloom"), 1);
        glUniform1i(glGetUniformLocation(progComposite, "uBloomOn"), doBloom ? 1 : 0);
        glUniform1f(glGetUniformLocation(progComposite, "uBloomIntensity"), bloomIntensity);
        glUniform1f(glGetUniformLocation(progComposite, "uExposure"), exposure);
        drawFullscreen();

        glBindVertexArray(0);
        glActiveTexture(GL_TEXTURE0);
        glEnable(GL_DEPTH_TEST);
        glEnable(GL_CULL_FACE);
    }

    void cleanup() {
        destroyTargets();
        if (vao) glDeleteVertexArrays(1, &vao);
        glDeleteProgram(progDown);
        glDeleteProgram(progUp);
        glDeleteProgram(progComposite);
        glDeleteProgram(progSSAO);
        glDeleteProgram(progBlur);
        glDeleteProgram(progRT);
        glDeleteProgram(progRTShadow);
        glDeleteProgram(progMoon);
        glDeleteQueries(2, timerQuery);
        if (noiseTex) glDeleteTextures(1, &noiseTex);
    }
};
