#include "camera.h"

#include <algorithm>

glm::vec3 Camera::forward() const {
    float y = glm::radians(yaw);
    float p = glm::radians(pitch);

    // Y-up spherical -> cartesian. Note Y comes from pitch alone; X and Z are
    // scaled by cos(pitch) so the vector stays unit length.
    return glm::normalize(glm::vec3(
        std::cos(p) * std::cos(y),
        std::sin(p),
        std::cos(p) * std::sin(y)));
}

glm::vec3 Camera::right() const {
    // Cross with WORLD up, not the camera's up. That keeps strafing
    // horizontal even when looking steeply up or down, which is what makes a
    // fly camera feel controllable.
    return glm::normalize(glm::cross(forward(), glm::vec3(0.0f, 1.0f, 0.0f)));
}

glm::mat4 Camera::viewMatrix() const {
    return glm::lookAt(position, position + forward(), glm::vec3(0.0f, 1.0f, 0.0f));
}

glm::mat4 Camera::projMatrix(float aspect) const {
    glm::mat4 proj = glm::perspective(glm::radians(fovDegrees), aspect, nearPlane, farPlane);

    // glm builds OpenGL projections, where NDC Y points up. Vulkan's points
    // down. One sign flip fixes the whole pipeline.
    //
    // GLM_FORCE_DEPTH_ZERO_TO_ONE (in vk_common.h) handles the other half of
    // the mismatch: OpenGL's depth range is -1..1, Vulkan's is 0..1.
    proj[1][1] *= -1.0f;

    return proj;
}

void updateCamera(Camera& cam, GLFWwindow* window, float deltaSeconds) {
    // ---- mouse look, while the right button is held ----
    //
    // Hold-to-look rather than permanent cursor capture: you can always let
    // go and reach the close button. GLFW_CURSOR_DISABLED hides the cursor
    // and removes the desktop's edge clamping, so you can keep turning past
    // the screen border.
    bool rightDown = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;

    if (rightDown && !cam.looking) {
        cam.looking = true;
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);

        // Seed the previous position on the frame we start looking, or the
        // first delta is the distance from wherever the cursor happened to
        // be — a violent snap.
        glfwGetCursorPos(window, &cam.lastCursorX, &cam.lastCursorY);
    }
    else if (!rightDown && cam.looking) {
        cam.looking = false;
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
    }

    if (cam.looking) {
        double x, y;
        glfwGetCursorPos(window, &x, &y);

        float dx = float(x - cam.lastCursorX);
        float dy = float(y - cam.lastCursorY);

        cam.lastCursorX = x;
        cam.lastCursorY = y;

        cam.yaw += dx * cam.lookSensitivity;

        // Screen Y grows downward, so subtract to make "push mouse forward"
        // mean "look up".
        cam.pitch -= dy * cam.lookSensitivity;

        // Clamp short of straight up/down. At exactly +-90 the forward vector
        // becomes parallel to world up and the right() cross product
        // degenerates to zero — the camera would flip inside out.
        cam.pitch = std::clamp(cam.pitch, -89.0f, 89.0f);
    }

    // ---- movement ----
    //
    // Multiplying by deltaSeconds is what makes speed frame-rate independent.
    // Skip it and the camera moves four times faster at 4000fps than at 1000.
    float speed = cam.moveSpeed * deltaSeconds;
    if (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) {
        speed *= cam.boostMultiplier;
    }

    glm::vec3 fwd = cam.forward();
    glm::vec3 rgt = cam.right();
    glm::vec3 worldUp(0.0f, 1.0f, 0.0f);

    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) cam.position += fwd * speed;
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) cam.position -= fwd * speed;
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) cam.position += rgt * speed;
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) cam.position -= rgt * speed;

    // Vertical movement uses WORLD up, so E always rises regardless of pitch.
    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) cam.position += worldUp * speed;
    if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) cam.position -= worldUp * speed;
}
