#pragma once
#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

struct Camera {
    glm::vec3 pos   = glm::vec3(0.0f, 18.0f, 45.0f);
    glm::vec3 front = glm::vec3(0.0f, 0.0f, -1.0f);
    glm::vec3 up    = glm::vec3(0.0f, 1.0f, 0.0f);
    glm::vec3 right = glm::vec3(1.0f, 0.0f, 0.0f);

    float yaw   = -90.0f;
    float pitch = -10.0f;
    float speed = 40.0f;
    float sensitivity = 0.12f;

    bool firstMouse = true;
    double lastX = 0.0, lastY = 0.0;

    void updateVectors() {
        glm::vec3 f;
        f.x = cos(glm::radians(yaw)) * cos(glm::radians(pitch));
        f.y = sin(glm::radians(pitch));
        f.z = sin(glm::radians(yaw)) * cos(glm::radians(pitch));
        front = glm::normalize(f);
        right = glm::normalize(glm::cross(front, glm::vec3(0.0f, 1.0f, 0.0f)));
        up    = glm::normalize(glm::cross(right, front));
    }

    void processKeyboard(GLFWwindow* win, float dt) {
        float v = speed * dt;
        if (glfwGetKey(win, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) v *= 3.0f;
        if (glfwGetKey(win, GLFW_KEY_W) == GLFW_PRESS) pos += front * v;
        if (glfwGetKey(win, GLFW_KEY_S) == GLFW_PRESS) pos -= front * v;
        if (glfwGetKey(win, GLFW_KEY_A) == GLFW_PRESS) pos -= right * v;
        if (glfwGetKey(win, GLFW_KEY_D) == GLFW_PRESS) pos += right * v;
        if (glfwGetKey(win, GLFW_KEY_E) == GLFW_PRESS) pos.y += v;
        if (glfwGetKey(win, GLFW_KEY_Q) == GLFW_PRESS) pos.y -= v;
    }

    // Arrow keys turn the camera (left/right = yaw, up/down = pitch). Used in free-fly AND follow mode.
    float turnSpeed = 90.0f;   // degrees per second
    void processTurnKeys(GLFWwindow* win, float dt) {
        float d = turnSpeed * dt;
        bool changed = false;
        if (glfwGetKey(win, GLFW_KEY_LEFT)  == GLFW_PRESS) { yaw   -= d; changed = true; }
        if (glfwGetKey(win, GLFW_KEY_RIGHT) == GLFW_PRESS) { yaw   += d; changed = true; }
        if (glfwGetKey(win, GLFW_KEY_UP)    == GLFW_PRESS) { pitch += d; changed = true; }
        if (glfwGetKey(win, GLFW_KEY_DOWN)  == GLFW_PRESS) { pitch -= d; changed = true; }
        if (changed) {
            pitch = glm::clamp(pitch, -89.0f, 89.0f);
            updateVectors();
        }
    }

    void processMouse(double xpos, double ypos) {
        if (firstMouse) { lastX = xpos; lastY = ypos; firstMouse = false; }
        float xoff = float(xpos - lastX) * sensitivity;
        float yoff = float(lastY - ypos) * sensitivity;
        lastX = xpos; lastY = ypos;

        yaw += xoff;
        pitch = glm::clamp(pitch + yoff, -89.0f, 89.0f);
        updateVectors();
    }

    glm::mat4 viewMatrix() const {
        return glm::lookAt(pos, pos + front, up);
    }
};