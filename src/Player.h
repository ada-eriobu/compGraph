#pragma once
// ---------------------------------------------------------------------------
// Player: drives the bot (movement, turning, collision, animation state) and the follow camera.
//
//  - Movement is camera relative: W goes "into the screen", A/D strafe, S comes back towards the camera.
//  - The bot turns to face where it is going; it cannot walk through buildings.
//  - The animation phase advances in proportion to the real ground speed, so the planted foot
//    never slides on the street.
// ---------------------------------------------------------------------------
#include "Bot.h"
#include "Camera.h"
#include "CityChunk.h"

#include <glm/gtc/constants.hpp>

struct PlayerInput {
    float forward = 0.0f;   // +1 = W, -1 = S
    float right   = 0.0f;   // +1 = D, -1 = A
    bool  sprint  = false;
};

struct Player {
    // tunables
    static constexpr float kRadius          = 1.2f;    // collision circle on the street (city units)
    static constexpr float kAccel           = 7.0f;    // how quickly speed follows the target (1/s)
    static constexpr float kTurnRate        = 9.0f;    // radians per second
    static constexpr float kCamDistance     = 14.0f;
    static constexpr float kCamTargetHeight = 4.4f;    // the camera looks at the bot's upper back

    glm::vec3 pos     = glm::vec3(0.0f);
    float     heading = glm::pi<float>();       // radians, 0 = +Z. Start facing -Z (away from the default camera)
    float     speed   = 0.0f;                   // commanded speed
    float     animSpeed = 0.0f;                 // speed actually achieved after collisions
    float     animPhase = 0.0f;                 // seconds into the stride loop
    float     blend   = 0.0f;                   // 0 standing .. 1 jogging
    glm::vec2 moveDir = glm::vec2(0.0f, -1.0f);

    static float wrapAngle(float a) {
        const float twoPi = 2.0f * glm::pi<float>();
        a = std::fmod(a + glm::pi<float>(), twoPi);
        if (a < 0.0f) a += twoPi;
        return a - glm::pi<float>();
    }

    void teleportTo(const glm::vec3& p, const CityManager& city) {
        pos = glm::vec3(p.x, 0.0f, p.z);
        speed = animSpeed = 0.0f;
        glm::vec2 p2(pos.x, pos.z);
        city.resolveCircle(p2, kRadius + 0.5f);
        pos.x = p2.x; pos.z = p2.y;
    }

    void update(const PlayerInput& in, const Camera& cam, const CityManager& city, float dt) {
        // Camera-relative directions on the ground plane
        glm::vec2 fwd(cam.front.x, cam.front.z);
        float fl = glm::length(fwd);
        fwd = (fl > 1e-4f) ? fwd / fl : glm::vec2(0.0f, -1.0f);
        glm::vec2 rgt(-fwd.y, fwd.x);

        glm::vec2 desired = fwd * in.forward + rgt * in.right;
        float dl = glm::length(desired);

        float targetSpeed = 0.0f;
        if (dl > 0.01f) {
            moveDir = desired / dl;
            targetSpeed = in.sprint ? Bot::kSprintSpeed : Bot::kWalkSpeed;

            float targetHeading = std::atan2(moveDir.x, moveDir.y);   // 0 = +Z, positive towards +X
            float diff = wrapAngle(targetHeading - heading);
            float step = kTurnRate * dt;
            heading = (std::abs(diff) <= step) ? targetHeading : heading + (diff > 0.0f ? step : -step);
            heading = wrapAngle(heading);
        }

        speed += (targetSpeed - speed) * (1.0f - std::exp(-kAccel * dt));
        if (targetSpeed == 0.0f && speed < 0.05f) speed = 0.0f;

        // Move, then push out of any building we ran into
        glm::vec2 before(pos.x, pos.z);
        glm::vec2 after = before + moveDir * speed * dt;
        city.resolveCircle(after, kRadius);
        pos.x = after.x; pos.z = after.y; pos.y = 0.0f;

        // Animation follows the distance actually covered (running into a wall slows the legs down)
        float achieved = (dt > 1e-5f) ? glm::length(after - before) / dt : 0.0f;
        animSpeed = std::min(speed, achieved);

        float clipRate = animSpeed / (Bot::kRigGroundSpeed * Bot::kScale);   // clip seconds per real second
        animPhase = std::fmod(animPhase + clipRate * dt, Bot::kLoopLength);

        // Full jog pose from half the walking speed upwards, smooth ramp below that
        float w = glm::clamp(animSpeed / (0.5f * Bot::kWalkSpeed), 0.0f, 1.0f);
        blend = w * w * (3.0f - 2.0f * w);
    }

    // Third-person camera: sits behind the bot along the camera's own view direction (mouse/arrow keys orbit it).
    // A ray towards the wanted position pulls the camera in when a building is in the way.
    void placeFollowCamera(Camera& cam, const CityManager& city) const {
        glm::vec3 target = pos + glm::vec3(0.0f, kCamTargetHeight, 0.0f);
        float dist = kCamDistance;
        float hit = city.rayHitDistance(target, -cam.front, dist + 0.6f);
        if (hit < dist + 0.6f) dist = std::max(1.5f, hit - 0.6f);
        cam.pos = target - cam.front * dist;
        cam.pos.y = std::max(cam.pos.y, 0.8f);
    }
};