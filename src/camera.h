#pragma once

// ---------------------------------------------------------------
// camera.h
//
// A fly camera. This is the piece that unlocks everything ahead of it —
// frustum culling, occlusion culling, LOD selection and cluster cone culling
// are all decisions about what the CAMERA can see, and none of them can be
// tested, tuned, or demonstrated from a fixed viewpoint.
//
// Convention: Y-up, right-handed, matching glTF.
//   yaw   rotates around +Y, 0 looks down -Z
//   pitch rotates around the camera's right axis, clamped to avoid gimbal flip
// ---------------------------------------------------------------

#include "vk_common.h"

struct Camera {
    glm::vec3 position{ 0.0f, 2.0f, 6.0f };

    float yaw = -90.0f;    // degrees. -90 looks down -Z
    float pitch = -10.0f;  // degrees. positive looks up

    float fovDegrees = 60.0f;
    float nearPlane = 0.1f;
    float farPlane = 500.0f;

    float moveSpeed = 6.0f;        // world units per second
    float boostMultiplier = 4.0f;  // while holding shift
    float lookSensitivity = 0.12f; // degrees per pixel of mouse movement

    // Internal: used to compute mouse delta across frames.
    bool  looking = false;
    double lastCursorX = 0.0;
    double lastCursorY = 0.0;

    glm::vec3 forward() const;
    glm::vec3 right() const;

    glm::mat4 viewMatrix() const;

    // Aspect comes from the swapchain extent, not the window constants —
    // that's what keeps the image undistorted through a resize.
    glm::mat4 projMatrix(float aspect) const;
};

// Call once per frame, before recording. Reads keyboard and mouse directly
// from GLFW rather than through a callback, because movement is a continuous
// state query ("is W down right now") rather than an event.
void updateCamera(Camera& cam, GLFWwindow* window, float deltaSeconds);
