#include "gameplay/controller.hpp"
#include "core/log.hpp"

#include <imgui.h>
#include <algorithm>
#include <cmath>

namespace aether {

void GameplayController::enterPlayMode(GLFWwindow* window, PhysicalCamera& cam, Scene& scene, EngineActions& actions) {
    cam.setMode(CameraMode::Play);
    playMode = true;
    droneCursorLocked = false;
    if (!character.active) {
        std::size_t prevMeshes = scene.meshes().size();
        glm::vec3 spawnPos(3.6f, 0.0f, 0.0f);
        f32 spawnYaw = -glm::half_pi<f32>();
        if (scene.activeShowcase() == ShowcaseSceneId::MotionSandbox) {
            spawnPos = glm::vec3(-3.0f, 0.0f, 0.0f);
            spawnYaw = glm::half_pi<f32>(); // facing +X down the central circle plaza & parkour obstacle course
        } else if (scene.activeShowcase() == ShowcaseSceneId::JungleRuins) {
            spawnPos = glm::vec3(-11.8f, -2.2f, -12.4f);
            spawnYaw = glm::radians(-135.0f); // face the towering sunlit Mayan pyramid
        } else if (scene.activeShowcase() == ShowcaseSceneId::AutomotiveShowroom) {
            spawnPos = glm::vec3(0.0f, 0.0f, 5.2f);
            spawnYaw = glm::pi<f32>();
        } else if (scene.activeShowcase() == ShowcaseSceneId::KinoDeakinsArchive) {
            spawnPos = glm::vec3(0.0f, 0.56f, -3.20f);
            spawnYaw = 0.0f;
        } else if (scene.activeShowcase() == ShowcaseSceneId::KinoNoirRainAlley) {
            spawnPos = glm::vec3(-2.18f, 0.0f, -0.95f);
            spawnYaw = glm::radians(34.0f);
        } else if (scene.activeShowcase() == ShowcaseSceneId::KinoVenetianNoir) {
            spawnPos = glm::vec3(-1.85f, 0.0f, -1.15f);
            spawnYaw = glm::radians(46.0f);
        } else if (scene.activeShowcase() == ShowcaseSceneId::KinoFireSanctuary) {
            spawnPos = glm::vec3(-1.95f, 0.0f, -0.06f);
            spawnYaw = glm::radians(-86.0f);
        } else if (scene.activeShowcase() != ShowcaseSceneId::Sponza &&
                   scene.activeShowcase() != ShowcaseSceneId::SponzaBase &&
                   scene.activeShowcase() != ShowcaseSceneId::SponzaIvy) {
            spawnPos = glm::vec3(0.0f, 0.0f, 2.0f);
            spawnYaw = glm::pi<f32>();
        }
        character.spawnOrAttach(scene, spawnPos, spawnYaw);
        if (scene.meshes().size() != prevMeshes) {
            actions.sceneGeometryAdded = true;
        }
        actions.sceneMutated = true;
    }
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
    m_firstMouse = true;
}

void GameplayController::exitPlayMode(GLFWwindow* window, PhysicalCamera& cam) {
    playMode = false;
    droneCursorLocked = false;
    cam.setMode(CameraMode::Orbit);
    if (character.active) {
        cam.targetOrbitPoint = character.position + glm::vec3(0.0f, 1.15f, 0.0f);
        cam.orbitTarget = cam.targetOrbitPoint;
        cam.targetOrbitDist = std::clamp(glm::length(cam.position - cam.orbitTarget), 1.5f, 8.0f);
        cam.orbitDistance = cam.targetOrbitDist;
    }
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
    m_firstMouse = true;
}

void GameplayController::launchProjectile(const PhysicalCamera& cam, Scene& scene, EngineActions& actions, f32 spreadX, f32 spreadY) {
    u32 mat = scene.glassBallMaterialId();
    if (projectileType == 1) mat = scene.goldBallMaterialId();
    else if (projectileType == 2) mat = scene.emissiveBallMaterialId();

    glm::vec3 aimDir = glm::normalize(cam.forward() + cam.right() * spreadX + cam.up() * spreadY);
    glm::vec3 spawnPos = cam.position + aimDir * 1.15f + glm::vec3(0.0f, -0.10f, 0.0f);
    glm::vec3 launchVel = aimDir * projectileSpeed + glm::vec3(0.0f, 1.4f, 0.0f);
    scene.spawnPhysicsSphere(spawnPos, launchVel, projectileRadius, mat, 2.2f);
    if (projectileType == 2) scene.rebuildEmissiveLights();
    actions.sceneMutated = true;
}

void GameplayController::update(GLFWwindow* window, PhysicalCamera& cam, Scene& scene, PhysicsWorld& physics,
                                f32 dt, EngineActions& actions) {
    if (!window) return;

    const ImGuiIO& io = ImGui::GetIO();
    bool uiMouse = io.WantCaptureMouse;
    bool uiKbd = io.WantCaptureKeyboard;

    auto keyPressedOnce = [&](int key, bool& state) -> bool {
        bool down = glfwGetKey(window, key) == GLFW_PRESS;
        bool trig = down && !state;
        state = down;
        return trig;
    };

    if (keyPressedOnce(GLFW_KEY_ESCAPE, m_escDown)) {
        if (playMode || droneCursorLocked || cam.mode == CameraMode::Play) {
            playMode = false;
            droneCursorLocked = false;
            cam.setMode(CameraMode::Orbit);
            glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
            m_firstMouse = true;
        }
    }

    if (keyPressedOnce(GLFW_KEY_F1, m_f1Down)) {
        exitPlayMode(window, cam);
    }
    if (keyPressedOnce(GLFW_KEY_F2, m_f2Down)) {
        cam.setMode(CameraMode::Drone);
        playMode = false;
        droneCursorLocked = false;
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
        m_firstMouse = true;
    }
    if (keyPressedOnce(GLFW_KEY_F3, m_f3Down)) {
        if (playMode) exitPlayMode(window, cam);
        else enterPlayMode(window, cam, scene, actions);
    }

    if (keyPressedOnce(GLFW_KEY_TAB, m_tabDown)) {
        if (cam.mode == CameraMode::Drone) {
            droneCursorLocked = !droneCursorLocked;
            glfwSetInputMode(window, GLFW_CURSOR, droneCursorLocked ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
        } else if (playMode) {
            exitPlayMode(window, cam);
        } else {
            enterPlayMode(window, cam, scene, actions);
        }
        m_firstMouse = true;
    }

    if (!playMode && character.active && character.firstPerson) {
        character.firstPerson = false;
        scene.setCharacterVisible(character.skeletonId, true);
    }

    if (fireRequested) {
        fireRequested = false;
        launchProjectile(cam, scene, actions);
    }
    if (burstRequested) {
        burstRequested = false;
        launchProjectile(cam, scene, actions, -0.06f, 0.02f);
        launchProjectile(cam, scene, actions,  0.00f, 0.00f);
        launchProjectile(cam, scene, actions,  0.06f, 0.02f);
    }
    if (clearProjectilesRequested) {
        clearProjectilesRequested = false;
        physics.grabbedEntity = INVALID_ENTITY;
        scene.clearDynamicProjectiles();
        actions.sceneMutated = true;
    }

    auto computeCastPose = [&](glm::vec3& outOrigin, glm::vec3& outDir) {
        outDir = cam.forward();
        if (playMode && character.active && !character.firstPerson) {
            outOrigin = character.position + glm::vec3(0.0f, 1.32f, 0.0f) + outDir * 0.55f + cam.right() * 0.18f;
        } else {
            outOrigin = cam.position + outDir * 0.72f - cam.up() * 0.14f + cam.right() * 0.12f;
        }
    };

    if (!uiKbd) {
        if (keyPressedOnce(GLFW_KEY_1, m_1Down) || keyPressedOnce(GLFW_KEY_B, m_bDown)) castFireballRequested = true;
        if (keyPressedOnce(GLFW_KEY_2, m_2Down)) castFlameJetRequested = true;
        if (keyPressedOnce(GLFW_KEY_3, m_3Down) || keyPressedOnce(GLFW_KEY_X, m_xDown)) castFireNovaRequested = true;
        if (keyPressedOnce(GLFW_KEY_4, m_4Down) || keyPressedOnce(GLFW_KEY_Z, m_zDown)) castFireVortexRequested = true;
        if (playMode && keyPressedOnce(GLFW_KEY_Q, m_qDown)) castFlameJetRequested = true;
    }

    if (castFireballRequested) {
        castFireballRequested = false;
        glm::vec3 orig, dir;
        computeCastPose(orig, dir);
        scene.castFireball(orig, dir, 16.0f, 30000.0f, 0.22f);
        actions.sceneMutated = true;
    }
    if (castFlameJetRequested) {
        castFlameJetRequested = false;
        glm::vec3 orig, dir;
        computeCastPose(orig, dir);
        scene.castFlameStream(orig, dir, 4.6f, 0.55f, 24.0f);
        actions.sceneMutated = true;
    }
    if (castFireNovaRequested) {
        castFireNovaRequested = false;
        glm::vec3 center = (playMode && character.active)
            ? (character.position + glm::vec3(0.0f, 0.08f, 0.0f))
            : (glm::vec3(cam.position.x, 0.08f, cam.position.z) + glm::normalize(glm::vec3(cam.forward().x, 0.0f, cam.forward().z) + glm::vec3(0.0f, 0.0f, 1e-4f)) * 2.2f);
        scene.castFireNova(center, 4.5f, 28.0f);
        actions.sceneMutated = true;
    }
    if (castFireVortexRequested) {
        castFireVortexRequested = false;
        glm::vec3 aimOrig, aimDir;
        computeCastPose(aimOrig, aimDir);
        PhysicsRayHit hit = physics.raycast(scene, cam.position, aimDir, 18.0f, true);
        glm::vec3 center = hit.hit ? hit.point : (aimOrig + aimDir * 4.5f);
        center.y = std::max(0.02f, center.y);
        scene.castFireVortex(center, 1.85f, 2.8f, 24.0f);
        actions.sceneMutated = true;
    }

    if (playMode && character.active) {
        scene.setCharacterFluidCollider(character.position + glm::vec3(0.0f, 0.95f, 0.0f), character.velocity, 0.45f);
    } else {
        scene.setCharacterFluidCollider(glm::vec3(0.0f), glm::vec3(0.0f), 0.0f);
    }

    if (!uiKbd) {
        if (keyPressedOnce(GLFW_KEY_P, m_pDown)) physics.paused = !physics.paused;
        if (keyPressedOnce(GLFW_KEY_R, m_rDown)) actions.resetScene = true;
        if (keyPressedOnce(GLFW_KEY_F5, m_f5Down)) actions.reloadShaders = true;
        if (keyPressedOnce(GLFW_KEY_F12, m_f12Down)) actions.captureScreenshot = true;
        if (!playMode && keyPressedOnce(GLFW_KEY_C, m_cDown)) actions.autofocus = true;
        if (keyPressedOnce(GLFW_KEY_G, m_gDown)) launchProjectile(cam, scene, actions);
        if (keyPressedOnce(GLFW_KEY_F, m_fDown)) {
            if (playMode) {
                actions.toggleFlashlight = true;
            } else if (cam.mode == CameraMode::Orbit) {
                cam.targetOrbitPoint = scene.environment().defaultOrbitTarget;
                cam.targetOrbitDist = glm::length(scene.environment().defaultCamPos - cam.targetOrbitPoint);
                cam.markMoved();
            }
        }
    }

    double mx = 0.0, my = 0.0;
    glfwGetCursorPos(window, &mx, &my);
    if (m_firstMouse) {
        m_lastMouseX = mx;
        m_lastMouseY = my;
        m_firstMouse = false;
    }
    f32 dx = static_cast<f32>(mx - m_lastMouseX);
    f32 dy = static_cast<f32>(my - m_lastMouseY);
    m_lastMouseX = mx;
    m_lastMouseY = my;

    bool lmb = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
    bool rmb = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
    bool mmb = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS;
    bool shift = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) ||
                 (glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS);
    bool alt = (glfwGetKey(window, GLFW_KEY_LEFT_ALT) == GLFW_PRESS) ||
               (glfwGetKey(window, GLFW_KEY_RIGHT_ALT) == GLFW_PRESS);

    // 1. ORBIT MODE (with full WASD + QE gliding & LMB/RMB orbit & Space/G sphere shooter)
    if (cam.mode == CameraMode::Orbit) {
        if (!uiKbd) {
            glm::vec3 flatFwd = glm::vec3(cam.forward().x, 0.0f, cam.forward().z);
            if (glm::dot(flatFwd, flatFwd) < 1e-6f) flatFwd = glm::vec3(0.0f, 0.0f, -1.0f);
            else flatFwd = glm::normalize(flatFwd);

            glm::vec3 panMove(0.0f);
            if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS) panMove += flatFwd;
            if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS) panMove -= flatFwd;
            if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) panMove += cam.right();
            if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS) panMove -= cam.right();
            if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) panMove += glm::vec3(0.0f, 1.0f, 0.0f);
            if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) panMove -= glm::vec3(0.0f, 1.0f, 0.0f);

            if (glm::dot(panMove, panMove) > 1e-6f) {
                f32 distScale = std::clamp(cam.orbitDistance / 3.5f, 0.12f, 1.4f);
                f32 spd = cam.moveSpeed * distScale * (shift ? 2.4f : 1.0f);
                glm::vec3 delta = glm::normalize(panMove) * (spd * std::min(dt, 0.05f));
                cam.targetOrbitPoint += delta;
                cam.orbitTarget += delta;
                cam.position += delta;
                cam.markMoved();
            }
            if (keyPressedOnce(GLFW_KEY_SPACE, m_spaceDown)) {
                launchProjectile(cam, scene, actions);
            }
        }

        if (!uiMouse) {
            if (((lmb && !blockViewportLmbOrbit && !shift && !alt) || rmb) && (dx != 0.0f || dy != 0.0f)) {
                cam.targetOrbitYawDeg -= dx * 0.25f;
                cam.targetOrbitPitchDeg = std::clamp(cam.targetOrbitPitchDeg + dy * 0.25f, -82.0f, 82.0f);
                cam.markMoved();
            }
            if ((mmb || (lmb && !blockViewportLmbOrbit && (shift || alt))) && (dx != 0.0f || dy != 0.0f)) {
                f32 panScale = cam.targetOrbitDist * 0.0014f;
                cam.targetOrbitPoint -= cam.right() * (dx * panScale);
                cam.targetOrbitPoint += cam.up() * (dy * panScale);
                cam.markMoved();
            }
            if (!blockViewportWheelZoom && std::abs(io.MouseWheel) > 0.001f) {
                f32 zoomFactor = std::pow(0.88f, io.MouseWheel);
                cam.targetOrbitDist = std::clamp(cam.targetOrbitDist * zoomFactor, 0.15f, 60.0f);
                cam.focusDistance = cam.targetOrbitDist;
                cam.markMoved();
            }
        }
        cam.stepOrbitDamping(dt);
    }
    // 2. CINEMA / FPV DRONE MODE (LMB or RMB drag look, Tab cursor lock, WASD + Arrow flight)
    else if (cam.mode == CameraMode::Drone) {
        if ((droneCursorLocked || (!uiMouse && (lmb || rmb))) && (dx != 0.0f || dy != 0.0f)) {
            cam.yawDeg += dx * cam.mouseSensitivity;
            cam.pitchDeg = std::clamp(cam.pitchDeg - dy * cam.mouseSensitivity, -89.0f, 89.0f);
            cam.markMoved();
        }
        if (!uiMouse && std::abs(io.MouseWheel) > 0.001f) {
            cam.droneCruiseSpeed = std::clamp(cam.droneCruiseSpeed * std::pow(1.12f, io.MouseWheel), 1.5f, 40.0f);
        }

        glm::vec3 thrust(0.0f);
        f32 lateralInput = 0.0f;
        f32 fwdInput = 0.0f;
        if (!uiKbd) {
            if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS) { thrust += cam.forward(); fwdInput += 1.0f; }
            if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS) { thrust -= cam.forward(); fwdInput -= 1.0f; }
            if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) { thrust += cam.right(); lateralInput += 1.0f; }
            if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS) { thrust -= cam.right(); lateralInput -= 1.0f; }
            if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS) {
                thrust += glm::vec3(0.0f, 1.0f, 0.0f);
            }
            if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS) {
                thrust -= glm::vec3(0.0f, 1.0f, 0.0f);
            }
        }

        f32 maxSpd = cam.droneCruiseSpeed * (shift ? 2.5f : 1.0f);
        if (glm::dot(thrust, thrust) > 1e-6f) {
            thrust = glm::normalize(thrust) * (maxSpd * cam.droneDrag);
        }
        f32 safeDt = std::min(dt, 0.05f);
        cam.droneVelocity += (thrust - cam.droneVelocity * cam.droneDrag) * safeDt;
        if (glm::length(cam.droneVelocity) > 1e-4f) {
            cam.position += cam.droneVelocity * safeDt;
            cam.markMoved();
        }

        // Realistic lateral bank roll & pitch tilt
        f32 targetRoll = cam.droneCinemaStabilizer ? (lateralInput * 12.0f) : (lateralInput * 22.0f);
        f32 targetPitchTilt = cam.droneCinemaStabilizer ? (-fwdInput * 3.0f) : (-fwdInput * 7.5f);
        f32 tiltAlpha = 1.0f - std::exp(-8.0f * safeDt);
        f32 prevRoll = cam.droneRollDeg;
        f32 prevPitchTilt = cam.dronePitchTiltDeg;
        cam.droneRollDeg += (targetRoll - cam.droneRollDeg) * tiltAlpha;
        cam.dronePitchTiltDeg += (targetPitchTilt - cam.dronePitchTiltDeg) * tiltAlpha;
        if (std::abs(cam.droneRollDeg - prevRoll) > 1e-3f || std::abs(cam.dronePitchTiltDeg - prevPitchTilt) > 1e-3f) cam.markMoved();
    }
    // 3. PLAYABLE CHARACTER MODE (3rd/1st-Person WASD + Sprint + Jump + Wave + Flashlight + Physics Orb Throw)
    else {
        if (playMode) {
            if (character.active) {
                CharacterInput ci{};
                ci.lookDeltaYawDeg   = dx * cam.mouseSensitivity;
                ci.lookDeltaPitchDeg = dy * cam.mouseSensitivity;
                if (!uiKbd) {
                    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS)    ci.moveForward += 1.0f;
                    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS)  ci.moveForward -= 1.0f;
                    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) ci.moveRight   += 1.0f;
                    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS)  ci.moveRight   -= 1.0f;
                    ci.sprint            = shift;
                    ci.jumpPressed       = keyPressedOnce(GLFW_KEY_SPACE, m_spaceDown);
                    ci.slidePressed      = keyPressedOnce(GLFW_KEY_LEFT_CONTROL, m_ctrlDown)
                                        || keyPressedOnce(GLFW_KEY_C, m_cDown)
                                        || keyPressedOnce(GLFW_KEY_X, m_xDown);
                    ci.crouchHeld        = (glfwGetKey(window, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS)
                                        || (glfwGetKey(window, GLFW_KEY_C) == GLFW_PRESS);
                    ci.wavePressed       = keyPressedOnce(GLFW_KEY_E, m_eDown);
                    ci.toggleFirstPerson = keyPressedOnce(GLFW_KEY_V, m_vDown);
                    ci.shovePressed      = keyPressedOnce(GLFW_KEY_J, m_jDown);
                    ci.knockdownPressed  = keyPressedOnce(GLFW_KEY_K, m_kDown);
                    ci.toggleRagdoll     = keyPressedOnce(GLFW_KEY_T, m_tDown);
                    ci.toggleZeroRoot    = keyPressedOnce(GLFW_KEY_Z, m_zDown);
                    ci.toggleStrafeLock  = keyPressedOnce(GLFW_KEY_Q, m_qDown);
                    ci.toggleParkour     = keyPressedOnce(GLFW_KEY_B, m_bDown);
                }
                character.step(scene, physics, cam, ci, dt);
            } else {
                if (dx != 0.0f || dy != 0.0f) {
                    cam.yawDeg += dx * cam.mouseSensitivity;
                    cam.pitchDeg = std::clamp(cam.pitchDeg - dy * cam.mouseSensitivity, -89.0f, 89.0f);
                    cam.markMoved();
                }
                f32 speed = cam.moveSpeed * (shift ? 2.4f : 1.0f);
                glm::vec3 move(0.0f);
                if (!uiKbd) {
                    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS) move += cam.forward();
                    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS) move -= cam.forward();
                    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) move += cam.right();
                    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS) move -= cam.right();
                }
                if (glm::dot(move, move) > 1e-6f) {
                    cam.position += glm::normalize(move) * speed * dt;
                    cam.markMoved();
                }
            }

            // LMB: Launch physical crystal/gold orb projectile
            if (lmb && !m_lmbDown) {
                launchProjectile(cam, scene, actions);
            }

            // RMB: Spring-grab physics objects
            if (rmb && !m_rmbDown) {
                PhysicsRayHit hit = physics.raycast(scene, cam.position, cam.forward(), 30.0f);
                if (hit.hit) {
                    physics.grabbedEntity = hit.entity;
                    physics.grabDistance = hit.distance;
                }
            } else if (rmb && physics.grabbedEntity != INVALID_ENTITY) {
                glm::vec3 target = cam.position + cam.forward() * physics.grabDistance;
                physics.applyGrabSpring(scene, target, dt);
            } else if (!rmb) {
                physics.grabbedEntity = INVALID_ENTITY;
            }
        }
    }

    m_lmbDown = lmb;
    m_rmbDown = rmb;
}

} // namespace aether
