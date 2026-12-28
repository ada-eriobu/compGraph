#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#define STB_IMAGE_IMPLEMENTATION
#include <stb/stb_image.h>

#include <render/shader.h>
#include "ShaderUtil.h"
#include "Camera.h"
#include "CityChunk.h"

// tinygltf (Lab 4) loads the bot. The bot has no textures, so tinygltf does not need its own stb_image.
#define TINYGLTF_IMPLEMENTATION
#define TINYGLTF_NO_STB_IMAGE
#define TINYGLTF_NO_STB_IMAGE_WRITE
#include "Bot.h"
#include "Player.h"
#include "PostProcess.h"
#include "Traffic.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {
int gWinW = 1280;
int gWinH = 720;

Camera gCam;
bool gCursorCaptured = true;
int  gFacadeStyle = 0;   // see keyCallback (key B)
bool gFollowCam = true;  // F: third-person follow camera <-> free-fly camera
bool gBloomOn = true;            // key 1
bool gSSAOOn  = true;            // key 2
bool gRTOn    = true;            // key 4: ray-traced reflections (off = cheap fake sky)
bool gRTShadowOn = true;         // key 5: ray-traced soft shadows (off = shadow map)
bool gShadowDebug = false;       // key 6: show only the ray-traced shadow visibility
bool gTrafficOn = true;          // key 7: cars
bool gAODebug = false;           // key 3: show only the occlusion buffer
bool gTeleportRequest = false;   // G (free-fly only): bring the bot to the camera

void framebufferSizeCallback(GLFWwindow*, int w, int h) {
    gWinW = std::max(1, w);
    gWinH = std::max(1, h);
}

void cursorPosCallback(GLFWwindow* win, double xpos, double ypos) {
    if (gCursorCaptured) {
        gCam.processMouse(xpos, ypos);
    } else {
        gCam.firstMouse = true;
    }
    (void)win;
}

void keyCallback(GLFWwindow* win, int key, int, int action, int) {
    if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) {
        glfwSetWindowShouldClose(win, GL_TRUE);
    }
    if (key == GLFW_KEY_TAB && action == GLFW_PRESS) {
        gCursorCaptured = !gCursorCaptured;
        glfwSetInputMode(win, GLFW_CURSOR,
                         gCursorCaptured ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
        gCam.firstMouse = true;
    }
    if (key == GLFW_KEY_F && action == GLFW_PRESS) gFollowCam = !gFollowCam;
    if (key == GLFW_KEY_G && action == GLFW_PRESS && !gFollowCam) gTeleportRequest = true;
    if (key == GLFW_KEY_1 && action == GLFW_PRESS) gBloomOn = !gBloomOn;
    if (key == GLFW_KEY_2 && action == GLFW_PRESS) gSSAOOn = !gSSAOOn;
    if (key == GLFW_KEY_3 && action == GLFW_PRESS) gAODebug = !gAODebug;
    if (key == GLFW_KEY_4 && action == GLFW_PRESS) gRTOn = !gRTOn;
    if (key == GLFW_KEY_5 && action == GLFW_PRESS) gRTShadowOn = !gRTShadowOn;
    if (key == GLFW_KEY_6 && action == GLFW_PRESS) gShadowDebug = !gShadowDebug;
    if (key == GLFW_KEY_7 && action == GLFW_PRESS) gTrafficOn = !gTrafficOn;
    if (key == GLFW_KEY_B && action == GLFW_PRESS) {
        gFacadeStyle = (gFacadeStyle + 1) % 3;   // 0 night windows + detail, 1 raw facades, 2 windows only
    }
}

PlayerInput readPlayerInput(GLFWwindow* win) {
    PlayerInput in;
    if (glfwGetKey(win, GLFW_KEY_W) == GLFW_PRESS) in.forward += 1.0f;
    if (glfwGetKey(win, GLFW_KEY_S) == GLFW_PRESS) in.forward -= 1.0f;
    if (glfwGetKey(win, GLFW_KEY_D) == GLFW_PRESS) in.right   += 1.0f;
    if (glfwGetKey(win, GLFW_KEY_A) == GLFW_PRESS) in.right   -= 1.0f;
    in.sprint = glfwGetKey(win, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS;
    return in;
}

// Bilinear resize so that images of different sizes can share one texture array.
void resizeRGBA(const unsigned char* src, int sw, int sh, unsigned char* dst, int dw, int dh) {
    for (int y = 0; y < dh; ++y) {
        float fy = (y + 0.5f) * sh / dh - 0.5f;
        int y0 = std::clamp((int)std::floor(fy), 0, sh - 1);
        int y1 = std::min(y0 + 1, sh - 1);
        float ty = fy - std::floor(fy);
        for (int x = 0; x < dw; ++x) {
            float fx = (x + 0.5f) * sw / dw - 0.5f;
            int x0 = std::clamp((int)std::floor(fx), 0, sw - 1);
            int x1 = std::min(x0 + 1, sw - 1);
            float tx = fx - std::floor(fx);
            for (int c = 0; c < 4; ++c) {
                float top = src[(y0 * sw + x0) * 4 + c] * (1 - tx) + src[(y0 * sw + x1) * 4 + c] * tx;
                float bot = src[(y1 * sw + x0) * 4 + c] * (1 - tx) + src[(y1 * sw + x1) * 4 + c] * tx;
                dst[(y * dw + x) * 4 + c] = (unsigned char)(top * (1 - ty) + bot * ty + 0.5f);
            }
        }
    }
}

// Loads the facade images into a GL_TEXTURE_2D_ARRAY. The first image that loads sets the layer size.
// Images that fail to load become neutral mid-grey (which means "no detail") instead of noise.
GLuint loadFacadeArray(const std::vector<std::string>& paths) {
    const int layers = static_cast<int>(paths.size());
    stbi_set_flip_vertically_on_load(true);   // row 0 = bottom of the image, so v grows with height

    struct Img { int w = 0, h = 0; std::vector<unsigned char> rgba; };
    std::vector<Img> imgs(layers);
    int targetW = 0, targetH = 0;
    for (int i = 0; i < layers; ++i) {
        int w = 0, h = 0, ch = 0;
        std::string resolved = findFile(paths[i]);
        unsigned char* data = stbi_load(resolved.c_str(), &w, &h, &ch, 4);
        if (!data) {
            std::cerr << "Warning: failed to load facade texture '" << resolved << "', using neutral grey.\n";
            continue;
        }
        imgs[i].w = w; imgs[i].h = h;
        imgs[i].rgba.assign(data, data + (size_t)w * h * 4);
        stbi_image_free(data);
        std::cout << "Loaded " << resolved << " (" << w << "x" << h << ")\n";
        if (targetW == 0) { targetW = w; targetH = h; }
    }
    if (targetW == 0) { targetW = 64; targetH = 64; }

    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_ARRAY, tex);
    // GL_SRGB8_ALPHA8: the JPGs are sRGB, so the GPU converts to linear on sampling and our lighting maths is correct
    glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_SRGB8_ALPHA8, targetW, targetH, layers,
                 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);

    std::vector<unsigned char> buf((size_t)targetW * targetH * 4);
    for (int i = 0; i < layers; ++i) {
        if (imgs[i].rgba.empty()) {
            std::fill(buf.begin(), buf.end(), (unsigned char)128);
        } else if (imgs[i].w == targetW && imgs[i].h == targetH) {
            buf = imgs[i].rgba;
        } else {
            resizeRGBA(imgs[i].rgba.data(), imgs[i].w, imgs[i].h, buf.data(), targetW, targetH);
        }
        glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, i, targetW, targetH, 1,
                        GL_RGBA, GL_UNSIGNED_BYTE, buf.data());
    }

    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    // Mirrored repeat: the AI-generated photos are not tileable, mirroring hides the seams
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_MIRRORED_REPEAT);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_MIRRORED_REPEAT);
    glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
    glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
    return tex;
}

// Directional orthographic shadow matrix snapped to texel steps to prevent shimmering
glm::mat4 computeSnappedLightSpaceMatrix(const glm::vec3& anchorPos,
                                         const glm::vec3& lightDirToLight,
                                         float halfExtent,
                                         int shadowRes) {
    glm::vec3 L = glm::normalize(lightDirToLight);
    glm::vec3 lightPos = anchorPos + L * 250.0f;
    glm::vec3 up = (std::abs(L.y) > 0.99f) ? glm::vec3(0, 0, 1) : glm::vec3(0, 1, 0);

    glm::mat4 lightView = glm::lookAt(lightPos, anchorPos, up);

    float worldUnitsPerTexel = (halfExtent * 2.0f) / static_cast<float>(shadowRes);
    glm::vec4 shadowOrigin = lightView * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
    shadowOrigin *= (1.0f / worldUnitsPerTexel);
    glm::vec4 roundedOrigin = glm::round(shadowOrigin);
    glm::vec4 roundOffset = (roundedOrigin - shadowOrigin) * worldUnitsPerTexel;

    lightView[3][0] += roundOffset.x;
    lightView[3][1] += roundOffset.y;

    glm::mat4 lightProj = glm::ortho(-halfExtent, halfExtent, -halfExtent, halfExtent, 10.0f, 600.0f);
    return lightProj * lightView;
}
} // namespace

int main() {
    if (!glfwInit()) {
        std::cerr << "Failed to init GLFW\n";
        return -1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

    GLFWwindow* window = glfwCreateWindow(gWinW, gWinH, "Tracing the Unbounded World", nullptr, nullptr);
    if (!window) {
        glfwTerminate();
        return -1;
    }
    glfwMakeContextCurrent(window);
    glfwSetFramebufferSizeCallback(window, framebufferSizeCallback);
    glfwSetCursorPosCallback(window, cursorPosCallback);
    glfwSetKeyCallback(window, keyCallback);
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

    if (gladLoadGL(glfwGetProcAddress) == 0) {
        std::cerr << "Failed to load GLAD\n";
        return -1;
    }

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    gCam.updateVectors();

    // Shaders
    // building.frag #includes building_common.glsl (shared with the ray tracer), so it goes through the include loader
    GLuint buildingProg = loadProgramWithIncludes(findFile("shaders/building.vert"), findFile("shaders/building.frag"));
    GLuint depthProg = LoadShadersFromFile(
        findFile("shaders/depth.vert").c_str(),
        findFile("shaders/depth.frag").c_str()
    );
    if (!buildingProg || !depthProg) {
        std::cerr << "Shader compilation failed\n";
        return -1;
    }

    // Shadow map FBO
    const int shadowRes = 2048;
    GLuint depthFBO = 0, depthTex = 0;
    glGenFramebuffers(1, &depthFBO);
    glGenTextures(1, &depthTex);
    glBindTexture(GL_TEXTURE_2D, depthTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, shadowRes, shadowRes,
                 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    float border[4] = {1.f, 1.f, 1.f, 1.f};
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border);

    glBindFramebuffer(GL_FRAMEBUFFER, depthFBO);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depthTex, 0);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    // City & textures
    CityManager city;
    city.initSharedMesh();
    GLuint facadeArray = loadFacadeArray({
        "assets/textures/facade0.jpg", "assets/textures/facade1.jpg", "assets/textures/facade2.jpg",
        "assets/textures/facade3.jpg", "assets/textures/facade4.jpg", "assets/textures/facade5.jpg"
    });

    // The controllable bot (Lab 4 skinning) and its controller
    Bot bot;
    if (!bot.initialize(findFile("assets/models/bot/bot.gltf"),
                        findFile("shaders/bot.vert"), findFile("shaders/bot.frag"),
                        findFile("shaders/bot_depth.vert"), findFile("shaders/depth.frag"))) {
        std::cerr << "Could not set up the bot (is assets/models/bot/bot.gltf + bot.bin in place?)\n";
        return -1;
    }
    Player player;

    // cars on the streets (deterministic, infinite: see Traffic.h)
    Traffic traffic;
    traffic.initialize();
    float simTime = 0.0f;

    // HDR scene buffer + bloom + tone mapping
    PostProcess post;
    if (!post.initialize(findFile("shaders/fullscreen.vert"), findFile("shaders/bloom_down.frag"),
                         findFile("shaders/bloom_up.frag"), findFile("shaders/post_composite.frag"),
                         findFile("shaders/ssao.frag"), findFile("shaders/ssao_blur.frag"),
                         findFile("shaders/rt_reflect.frag"),
                         findFile("shaders/rt_shadow.frag"), findFile("shaders/moon_resolve.frag"))) return -1;

    // Uniform locations
    GLint bModelLoc      = glGetUniformLocation(buildingProg, "model");
    GLint bViewLoc       = glGetUniformLocation(buildingProg, "view");
    GLint bProjLoc       = glGetUniformLocation(buildingProg, "projection");
    GLint bLightSpaceLoc = glGetUniformLocation(buildingProg, "lightSpaceMatrix");
    GLint bFacadeLoc     = glGetUniformLocation(buildingProg, "facadeArray");
    GLint bShadowLoc     = glGetUniformLocation(buildingProg, "shadowMap");
    GLint bTexLayerLoc   = glGetUniformLocation(buildingProg, "texLayer");
    GLint bIsGlassLoc    = glGetUniformLocation(buildingProg, "isGlass");
    GLint bIsGroundLoc   = glGetUniformLocation(buildingProg, "isGround");
    GLint bStyleLoc      = glGetUniformLocation(buildingProg, "facadeStyle");
    GLint bRTLoc         = glGetUniformLocation(buildingProg, "rtReflections");
    GLint bIsCarLoc      = glGetUniformLocation(buildingProg, "isCar");
    GLint bCamPosLoc     = glGetUniformLocation(buildingProg, "cameraPos");
    GLint bLightDirLoc   = glGetUniformLocation(buildingProg, "lightDir");
    GLint bLightColLoc   = glGetUniformLocation(buildingProg, "lightColor");
    GLint bFogColLoc     = glGetUniformLocation(buildingProg, "fogColor");
    GLint bFogDensLoc    = glGetUniformLocation(buildingProg, "fogDensity");

    GLint dModelLoc      = glGetUniformLocation(depthProg, "model");
    GLint dLightSpaceLoc = glGetUniformLocation(depthProg, "lightSpaceMatrix");

    const glm::vec3 lightDir = glm::normalize(glm::vec3(0.45f, 0.8f, 0.35f));
    const glm::vec3 lightColor(1.1f, 1.15f, 1.35f);
    // The scene buffer is linear HDR now, so the fog/background colour must be linear too.
    // (The old display-space value 0.03,0.04,0.08 converted with gamma 2.2 keeps the horizon looking the same.)
    const glm::vec3 fogColor = glm::pow(glm::vec3(0.03f, 0.04f, 0.08f), glm::vec3(2.2f));
    const float fogDensity = 0.0028f;

    double lastTime = glfwGetTime();
    double fpsAccumTime = 0.0;
    int fpsFrames = 0;

    while (!glfwWindowShouldClose(window)) {
        double now = glfwGetTime();
        float dt = static_cast<float>(now - lastTime);
        lastTime = now;

        // ---- input + simulation ----
        gCam.processTurnKeys(window, dt);                 // arrow keys turn the camera in both modes
        if (gTeleportRequest) { player.teleportTo(gCam.pos, city); gTeleportRequest = false; }
        if (gFollowCam) {
            player.update(readPlayerInput(window), gCam, city, dt);   // WASD drives the bot
            player.placeFollowCamera(gCam, city);
        } else {
            gCam.processKeyboard(window, dt);                          // WASD/QE fly the camera
            player.update(PlayerInput(), gCam, city, dt);              // the bot just stands there
        }
        bot.setPose(player.animPhase, player.blend);
        glm::mat4 botModel = bot.modelMatrix(player.pos, player.heading);
        city.updateChunks(gCam.pos);

        // traffic: regenerate the cars around the camera for this instant and hand the nearest ones to the ray tracer
        simTime += dt;
        if (gTrafficOn) {
            traffic.update(simTime, gCam.pos);
            traffic.rtBoxes(gCam.pos, post.rt.boxC, post.rt.boxH, post.rt.boxCol);
        } else {
            traffic.cars.clear(); traffic.indexCount = 0;
            post.rt.boxC.clear(); post.rt.boxH.clear(); post.rt.boxCol.clear();
        }

        glm::mat4 lightSpace = computeSnappedLightSpaceMatrix(gCam.pos, lightDir, 240.0f, shadowRes);

        // Pass 1: directional shadow map
        glViewport(0, 0, shadowRes, shadowRes);
        glBindFramebuffer(GL_FRAMEBUFFER, depthFBO);
        glClear(GL_DEPTH_BUFFER_BIT);
        glUseProgram(depthProg);
        glUniformMatrix4fv(dLightSpaceLoc, 1, GL_FALSE, &lightSpace[0][0]);
        city.render(depthProg, dModelLoc, -1, -1);
        {   // cars cast shadows into the shadow map too (used when ray-traced shadows are off)
            glUseProgram(depthProg);
            const glm::mat4 identity(1.0f);
            glUniformMatrix4fv(dModelLoc, 1, GL_FALSE, &identity[0][0]);
            traffic.draw();
        }
        bot.renderDepth(botModel, lightSpace);


        // Pass 2: main render (street slab + chunks)
        post.resize(gWinW, gWinH);                    // no-op unless the window changed size
        post.bloomEnabled = gBloomOn;
        post.ssaoEnabled  = gSSAOOn;
        post.aoDebug      = gAODebug;
        post.rtEnabled    = gRTOn;
        post.rtShadowsEnabled = gRTShadowOn;
        post.shadowDebug  = gShadowDebug;
        post.bindScene();                             // from here on we draw into the HDR texture, not the window
        post.clearScene(fogColor);                    // colour = fog, normals/moonlight = 0, depth = 1

        glm::mat4 view = gCam.viewMatrix();
        glm::mat4 proj = glm::perspective(glm::radians(55.0f),
                                         static_cast<float>(gWinW) / gWinH, 0.5f, 900.0f);

        glUseProgram(buildingProg);
        glUniformMatrix4fv(bViewLoc, 1, GL_FALSE, &view[0][0]);
        glUniformMatrix4fv(bProjLoc, 1, GL_FALSE, &proj[0][0]);
        glUniformMatrix4fv(bLightSpaceLoc, 1, GL_FALSE, &lightSpace[0][0]);
        glUniform3fv(bCamPosLoc, 1, &gCam.pos[0]);
        glUniform3fv(bLightDirLoc, 1, &lightDir[0]);
        glUniform3fv(bLightColLoc, 1, &lightColor[0]);
        glUniform3fv(bFogColLoc, 1, &fogColor[0]);
        glUniform1f(bFogDensLoc, fogDensity);
        glUniform1i(bStyleLoc, gFacadeStyle);
        glUniform1i(bRTLoc, gRTOn ? 1 : 0);
        glUniform1i(bIsCarLoc, 0);

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D_ARRAY, facadeArray);
        glUniform1i(bFacadeLoc, 0);

        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, depthTex);
        glUniform1i(bShadowLoc, 1);

        // Ground plane centered under the camera (snapped to chunk grid so it never slides)
        float groundSnap = CityManager::CHUNK_SIZE;
        glm::vec3 groundCenter(
            std::floor(gCam.pos.x / groundSnap) * groundSnap + groundSnap * 0.5f,
            -0.5f,
            std::floor(gCam.pos.z / groundSnap) * groundSnap + groundSnap * 0.5f
        );
        glm::mat4 groundModel = glm::translate(glm::mat4(1.0f), groundCenter) *
                                glm::scale(glm::mat4(1.0f), glm::vec3(900.0f, 0.5f, 900.0f));
        glUniformMatrix4fv(bModelLoc, 1, GL_FALSE, &groundModel[0][0]);
        glUniform1i(bTexLayerLoc, 0);
        glUniform1i(bIsGlassLoc, 0);
        glUniform1i(bIsGroundLoc, 1);
        glBindVertexArray(city.boxVAO);
        glDrawElements(GL_TRIANGLES, 36, GL_UNSIGNED_INT, nullptr);
        glBindVertexArray(0);
        glUniform1i(bIsGroundLoc, 0);

        // Buildings
        city.render(buildingProg, bModelLoc, bTexLayerLoc, bIsGlassLoc);

        // Cars: one mesh, already in world space. building.frag shades them from the uv material code.
        {
            glUseProgram(buildingProg);
            const glm::mat4 identity(1.0f);
            glUniformMatrix4fv(bModelLoc, 1, GL_FALSE, &identity[0][0]);
            glUniform1i(bIsCarLoc, 1);
            traffic.draw();
            glUniform1i(bIsCarLoc, 0);
        }

        // The bot, lit/shadowed/fogged like the buildings
        SceneLighting sl;
        sl.view = view; sl.projection = proj; sl.lightSpace = lightSpace;
        sl.cameraPos = gCam.pos; sl.lightDir = lightDir; sl.lightColor = lightColor;
        sl.fogColor = fogColor; sl.fogDensity = fogDensity; sl.shadowMap = depthTex;
        bot.render(botModel, sl);

        // everything the ray tracer needs to know about the frame
        post.rt.view = view; post.rt.camPos = gCam.pos;
        post.rt.lightDir = lightDir; post.rt.lightColor = lightColor;
        post.rt.fogColor = fogColor; post.rt.fogDensity = fogDensity;
        post.rt.facadeStyle = gFacadeStyle; post.rt.facadeArray = facadeArray;
        bot.getCapsules(botModel, post.rt.capA, post.rt.capB);
        post.rt.botBound = glm::vec4(player.pos + glm::vec3(0.0f, 0.5f * Bot::kWorldHeight, 0.0f), 0.75f * Bot::kWorldHeight);
        post.present(gWinW, gWinH, proj);                  // bloom + tone mapping -> window

        // FPS in window title
        ++fpsFrames;
        fpsAccumTime += dt;
        if (fpsAccumTime >= 1.0) {
            double fps = fpsFrames / fpsAccumTime;
            std::ostringstream title;
            title << "Tracing the Unbounded World | " << std::fixed << std::setprecision(1) << fps << " FPS | " << (gFollowCam ? "follow camera" : "free-fly camera") << " | bloom " << (gBloomOn ? "on" : "off") << " | ssao " << (gSSAOOn ? "on" : "off") << " | rt refl " << (gRTOn ? "on" : "off") << " | rt shadow " << (gRTShadowOn ? "on" : "off")
                  << " | cars " << traffic.cars.size() << " | ray tracing " << std::setprecision(2) << post.rtGpuMs << " ms";
            glfwSetWindowTitle(window, title.str().c_str());
            fpsFrames = 0;
            fpsAccumTime = 0.0;
        }

        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    traffic.cleanup();
    post.cleanup();
    bot.cleanup();
    city.cleanup();
    glDeleteTextures(1, &facadeArray);
    glDeleteTextures(1, &depthTex);
    glDeleteFramebuffers(1, &depthFBO);
    glDeleteProgram(buildingProg);
    glDeleteProgram(depthProg);
    glfwTerminate();
    return 0;
}