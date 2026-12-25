#pragma once
// ---------------------------------------------------------------------------
// PostProcess: everything that happens between "the scene is drawn" and "pixels reach the screen".
//
//   1. The scene is rendered into a 16-bit float framebuffer (so colours can be brighter than 1.0).
//   2. Bloom: bright parts are extracted and blurred with a chain of progressively smaller textures.
//        down:  scene -> level 0 (half res, thresholded) -> level 1 -> ... -> level N-1   (13-tap filter)
//        up:    level N-1 -> level N-2 -> ... -> level 0, each step ADDED onto the larger level (tent filter)
//      Small levels give wide, soft glow; large levels give tight glow; their sum looks like real light scatter.
//      (Technique: Jimenez, "Next Generation Post Processing in Call of Duty: Advanced Warfare", SIGGRAPH 2014.)
//   3. Composite: scene + bloom -> exposure -> filmic tone mapping -> gamma -> default framebuffer.
//
// The depth buffer is a texture (sceneDepth) so that screen-space ambient occlusion can read it later.
// ---------------------------------------------------------------------------
#include <glad/gl.h>
#include <glm/glm.hpp>
#include <render/shader.h>

#include <algorithm>
#include <iostream>
#include <string>

struct PostProcess {
    // ---- settings, changed at runtime from main.cpp ----
    bool  bloomEnabled   = true;
    float exposure       = 1.0f;
    float bloomThreshold = 1.0f;    // HDR brightness above which pixels start to glow
    float bloomKnee      = 0.6f;    // softness of the threshold
    float bloomIntensity = 0.18f;
    float bloomRadius    = 1.0f;

    static constexpr int kMaxLevels = 7;

    int    width = 0, height = 0, levels = 0;
    GLuint sceneFBO = 0, sceneColor = 0, sceneDepth = 0;
    GLuint bloomTex[kMaxLevels] = {}, bloomFBO[kMaxLevels] = {};
    int    levelW[kMaxLevels] = {}, levelH[kMaxLevels] = {};

    GLuint vao = 0;   // empty VAO: the fullscreen triangle has no vertex data
    GLuint progDown = 0, progUp = 0, progComposite = 0;

    bool initialize(const std::string& fullscreenVert, const std::string& downFrag,
                    const std::string& upFrag, const std::string& compositeFrag) {
        progDown      = LoadShadersFromFile(fullscreenVert.c_str(), downFrag.c_str());
        progUp        = LoadShadersFromFile(fullscreenVert.c_str(), upFrag.c_str());
        progComposite = LoadShadersFromFile(fullscreenVert.c_str(), compositeFrag.c_str());
        if (!progDown || !progUp || !progComposite) {
            std::cerr << "Failed to load post-processing shaders\n";
            return false;
        }
        glGenVertexArrays(1, &vao);
        return true;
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
        sceneFBO = sceneColor = sceneDepth = 0;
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
        complete("scene");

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

    // Everything drawn after this call goes into the HDR scene texture
    void bindScene() const {
        glBindFramebuffer(GL_FRAMEBUFFER, sceneFBO);
        glViewport(0, 0, width, height);
    }

    void drawFullscreen() const { glDrawArrays(GL_TRIANGLES, 0, 3); }

    // Bloom + tone mapping, written to the default framebuffer (the window)
    void present(int outW, int outH) {
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_CULL_FACE);
        glBindVertexArray(vao);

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
    }
};