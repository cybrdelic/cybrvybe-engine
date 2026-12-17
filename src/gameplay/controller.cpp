#include "core/engine_config.hpp"
#include "gameplay/controller.hpp"
#include "gameplay/street_save.hpp"
#include "gameplay/trial_store.hpp"
#include "gameplay/live_play.hpp"
#include "gameplay/live_rules.cpp"
#include "core/log.hpp"
#include "core/street_perf.hpp"

#include <imgui.h>
#include "gameplay/vehicle_worker.hpp"
#include <algorithm>
#include <cmath>

namespace aether {

void GameplayController::enterPlayMode(GLFWwindow* window, PhysicalCamera& cam, Scene& scene, PhysicsWorld& physics, EngineActions& actions) {
    const bool hasStreet = scene.worldProfile().hasStreetNpcsAndTraffic;
    const bool isOpenWorld = scene.worldProfile().isOpenWorld;
    if (isOpenWorld && !street.begin(scene, physics, cam)) {
        AETHER_WARN("Walk", "No clear floor at this camera or any street preset");
        return;
    }
    cam.setMode(CameraMode::Play);
    playMode = true;
    droneCursorLocked = false;
    if (street.active() || !character.active) {
        std::size_t prevMeshes = scene.meshes().size();
        glm::vec3 spawnPos(3.6f, 0.0f, 0.0f);
        f32 spawnYaw = -glm::half_pi<f32>();
        if (street.active()) {
            courier={};
            if (hasStreet) {
                const auto layout=street_save::path();
                if(!layout.empty()){
                    std::ifstream progress(layout.parent_path()/"courier.txt");
                    if(progress) courier.read(progress);
                }
            }
            footTrial={};
            const auto file=handling::trialFile(3);
            if(!file.empty()) {
                std::ifstream saved(file);
                if(saved) footTrial.saveFailed=!handling::readTrial(saved,footTrial);
            }
            spawnPos = street.spawn;
            spawnYaw = street.yaw;
            if(hasStreet && street_perf::enabled && aether::envCStr("IV_WEST_INTERIOR")){
                spawnPos={85.95f,-.245f,9.07f};
                spawnYaw=-glm::half_pi<f32>();
            }
            character.firstPerson = false;
        } else if (scene.environment().hasPlayerSpawn) {
            spawnPos = scene.environment().playerSpawnPos;
            spawnYaw = scene.environment().playerSpawnYawRad;
            const PhysicsRayHit ground = physics.raycast(scene, {spawnPos.x, spawnPos.y + 3.0f, spawnPos.z}, {0.0f, -1.0f, 0.0f}, 8.0f, true);
            if (ground.hit) spawnPos.y = ground.point.y + 0.04f;
            character.firstPerson = false;
        } else if (scene.activeShowcase() == ShowcaseSceneId::MotionSandbox) {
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
        character.setWorldSystems(&destruction, &vehicles, (street.active() && hasStreet) ? &people : nullptr);
        if (street.active() && !game.propsLoaded) {
            // Preload all 3 authored firearms & kinematic VFX on Play entry (eliminates the 470-790ms mid-game hitch on first equip!)
            scene.ensureActionWeaponProps();
            game.propsLoaded = true;
        }
        if (street.active() && hasStreet) {
            destruction.ensurePools(scene);
            if (auto* wm = scene.activeWorldModule()) wm->populateVehicles(vehicles, scene, physics);
            vehicles.startTraffic(scene,physics);
            people.start(scene,physics,character.skeletonId);
            destruction.beginLayout(scene);
            props.bind(scene);
        } else if (!scene.environment().vehicleSpawns.empty()) {
            destruction.ensurePools(scene);
            vehicles.spawnFromSceneManifest(scene, physics);
        }
        if (scene.meshes().size() != prevMeshes) {
            actions.sceneGeometryAdded = true;
        }
        actions.sceneMutated = true;
    }
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
    if (glfwRawMouseMotionSupported())
        glfwSetInputMode(window, GLFW_RAW_MOUSE_MOTION, GLFW_TRUE);
    m_firstMouse = true;
}

void GameplayController::exitPlayMode(GLFWwindow* window, PhysicalCamera& cam, Scene* scene, const PhysicsWorld* physics) {
    if (vehicles.isInVehicle() && scene && physics) {
        vehicles.forceExitImmediate(character.position, *physics, *scene, character.weaponAudio());
        character.teleportTo(*scene, character.position, character.charYawRad);
        m_wasInVehicle = false;
    }
    if (physics) {
        physics->setIgnoreVehicleIdx(-1);
    }
    if (scene) {
        scene->setPathTracedOptic(Scene::PathTracedOpticState{});
    }
    character.weaponAudio().clearVehicleAudio();
    character.weaponAudio().setMuted(true);
    vehicleCockpitView = false;
    gamepad.stop();
    m_gait = {};
    m_strikeTime = 0;
    playMode = false;
    droneCursorLocked = false;
    const bool restore = street.active();
    if (restore) {
        if (scene) {
            character.hideWeaponsAndOpticForVehicle(*scene);
            destruction.reset(*scene);
            props.reset(*scene);
            people.show(*scene,false); vehicles.walkers.clear();
            scene->tireTraces={};
            if (character.active) scene->setCharacterVisible(character.skeletonId, false);
        }
        street.end(cam);
        game={};
    }
    else cam.setMode(CameraMode::Orbit);
    if (!restore && character.active) {
        cam.targetOrbitPoint = character.position + glm::vec3(0.0f, 1.15f, 0.0f);
        cam.orbitTarget = cam.targetOrbitPoint;
        cam.targetOrbitDist = std::clamp(glm::length(cam.position - cam.orbitTarget), 1.5f, 8.0f);
        cam.orbitDistance = cam.targetOrbitDist;
    }
    if (glfwRawMouseMotionSupported())
        glfwSetInputMode(window, GLFW_RAW_MOUSE_MOTION, GLFW_FALSE);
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
    if (todNoticeTimer > 0.0f) todNoticeTimer = std::max(0.0f, todNoticeTimer - dt);

    static play::LivePlay live;
    const bool hasStreet = scene.worldProfile().hasStreetNpcsAndTraffic;
    const bool openWorld = scene.worldProfile().isOpenWorld;
    if (hasStreet) {
        static const auto root = std::filesystem::path(AETHER_SHADER_DIR).parent_path();
        live.poll(root);
    }
    const ImGuiIO& io = ImGui::GetIO();
    bool uiMouse = io.WantCaptureMouse;
    bool uiKbd = io.WantCaptureKeyboard;
    const bool focused = glfwGetWindowAttrib(window, GLFW_FOCUSED) == GLFW_TRUE;
    auto pad = gamepad.poll(focused && !io.WantTextInput, dt);
    if (street.active()) pad = streetBindings(pad, vehicles.isInVehicle(), game.slot != 0);
    // Isolated offscreen verification exercises the real movement and collision path.
    const bool testWalk = !focused && street.active() && aether::envCStr("CYBRVYBE_LIVE_CHECK") &&
                          aether::envCStr("CYBRVYBE_CHECK_WALK");
    if (street.active() && ((!focused && !testWalk) || io.WantTextInput)) {
        m_gait = {};
        m_firstMouse = true;
        return;
    }

    // Scripted pad edges are confined to a hidden, uniquely named private walk.
    static int probeFrame=0;
    const bool probe=testWalk && aether::envCStr("CYBRVYBE_AGENT_SESSION") && aether::envCStr("CYBRVYBE_CHECK_ACTIONS");
    static int cameraFrame=0;
    const bool cameraProbe=testWalk && aether::envCStr("CYBRVYBE_AGENT_SESSION") &&
        aether::envCStr("CYBRVYBE_CHECK_CAMERA");
    const bool momentumProbe=testWalk && aether::envCStr("CYBRVYBE_AGENT_SESSION") &&
        aether::envCStr("CYBRVYBE_CHECK_MOMENTUM");
    // Optional isolated private showcase/test probe for optics, pistol recoil, destruction & vehicles!
    const bool featureProbe = testWalk && aether::envCStr("CYBRVYBE_AGENT_SESSION") &&
        (aether::envCStr("CYBR_TEST_WEAPON") || aether::envCStr("CYBR_TEST_DRIVE"));
    static int featureFrame = 0;
    bool featureDrive = false;
    bool featureDriveGas = false;
    if (featureProbe) {
        ++featureFrame;
        if (const char* wEnv = aether::envCStr("CYBR_TEST_WEAPON")) {
            const int wSlot = std::clamp(std::atoi(wEnv), 0, 3);
            if (featureFrame == 2) {
                game.equip(wSlot);
                if (aether::envCStr("CYBR_TEST_ADS_FP")) {
                    character.firstPerson = true;
                    if (character.skeletonId < scene.skeletons().size()) scene.setCharacterVisible(character.skeletonId, false);
                }
                if (aether::envCStr("CYBR_TEST_G33")) character.setOpticMagnified(true);
            }
            if (aether::envCStr("CYBR_TEST_ADS_FP") && featureFrame >= 4) pad.aim = true;
            if (const char* fEnv = aether::envCStr("CYBR_TEST_FIRE_FRAME")) {
                const int fAt = std::atoi(fEnv);
                if (featureFrame >= fAt && featureFrame < fAt + 3) pad.fire = true;
            }
        }
        if (const char* dEnv = aether::envCStr("CYBR_TEST_DRIVE")) {
            featureDrive = true;
            const int dIdx = std::clamp(std::atoi(dEnv), 0, 3);
            if (featureFrame == 2 && vehicles.hasVehicles()) {
                vehicles.enterVehicleByIndex(dIdx, character.position, character.charYawRad, character.weaponAudio(), true);
                character.hideWeaponsAndOpticForVehicle(scene);
                m_wasInVehicle = true;
                vehicleCockpitView = (aether::envCStr("CYBR_TEST_COCKPIT") != nullptr);
            }
            if (featureFrame >= 10 && featureFrame <= 45) featureDriveGas = true;
        }
    }
    if(momentumProbe) {
        static int count=0;
        ++count;
        pad.forward=count<=15 ? 1.f : 0.f;
        pad.jump=pad.stunt=count==15;
        const auto p=character.position, v=character.velocity;
        if(count>=15)
            AETHER_INFO("Agent","Motion %d %d %.4f %.4f %.4f %.4f %.4f %.4f %d",
                count,int(game.stunt),game.stuntTime,p.x,p.y,p.z,v.x,v.z,int(character.grounded));
    }
    if(cameraProbe) {
        ++cameraFrame;
        if(cameraFrame==2) game.equip(1);
        pad.aim=cameraFrame>=8;
        pad.aimView=cameraFrame==26 || cameraFrame==60;
        pad.forward=cameraFrame>27 && cameraFrame<59 ? 1.f : 0.f;
    }
    if(probe) {
        static int stuntPhase = 0;
        static int groundHold = 0;
        static float stuntAge = 0.0f;
        ++probeFrame;
        pad.map=probeFrame==4;
        pad.down=probeFrame==5;
        pad.accept=probeFrame==6;
        pad.options=probeFrame==8 || probeFrame==10;
        pad.wheel=probeFrame>=12 && probeFrame<=15;
        pad.selectorX=1;
        pad.aim=probeFrame>=23 && probeFrame<29;
        pad.fire=probeFrame==19 || (probeFrame>=24 && probeFrame<27);
        pad.reload=probeFrame==29;
        if(probeFrame==32) game.equip(0);
        // Frame-rate-independent stunt sequencer (waits for clean grounded landing between stunts at both 60 FPS and 105+ FPS!)
        if (probeFrame >= 34) {
            stuntAge += std::clamp(dt, 0.0f, 0.05f);
            if (stuntPhase == 0) {
                pad.jump = pad.stunt = true; pad.right = 1.0f;
                stuntPhase = 1; groundHold = 0; stuntAge = 0.0f;
            } else if (stuntPhase == 1 || stuntPhase == 3 || stuntPhase == 5) {
                if (stuntAge > 0.25f && game.stunt == StreetGame::None && character.grounded) {
                    if (++groundHold >= 3) {
                        AETHER_INFO("Agent","ActionStage stage=land%d frame=%d screen=%d marker=%d slot=%d ammo=%d reload=%.2f stunt=%d grounded=%d",
                            (stuntPhase + 1) / 2, probeFrame, int(game.screen), game.objective, game.slot, game.ammo[1], game.reload, int(game.stunt), int(character.grounded));
                        ++stuntPhase; groundHold = 0; stuntAge = 0.0f;
                    }
                } else {
                    groundHold = 0;
                }
            } else if (stuntPhase == 2) {
                pad.jump = pad.stunt = true; pad.right = 0.0f;
                stuntPhase = 3; groundHold = 0; stuntAge = 0.0f;
            } else if (stuntPhase == 4) {
                pad.jump = pad.stunt = true; pad.right = -1.0f;
                stuntPhase = 5; groundHold = 0; stuntAge = 0.0f;
            }
        }
        static int prevLoggedStunt = 0;
        if (int(game.stunt) != prevLoggedStunt && int(game.stunt) != 0) {
            AETHER_INFO("Agent","ActionStage stage=stunt%d frame=%d screen=%d marker=%d slot=%d ammo=%d reload=%.2f stunt=%d grounded=%d",
                (stuntPhase + 1) / 2, probeFrame, int(game.screen), game.objective, game.slot, game.ammo[1], game.reload, int(game.stunt), int(character.grounded));
        }
        prevLoggedStunt = int(game.stunt);
        if(probeFrame==7 || probeFrame==9 || probeFrame==14 || probeFrame==31 || probeFrame==35 || probeFrame==90 || probeFrame==93 || probeFrame==148 || probeFrame==150 || probeFrame==205)
            AETHER_INFO("Agent","Action frame=%d screen=%d marker=%d slot=%d ammo=%d reload=%.2f stunt=%d feet=%.2f %.2f %.2f grounded=%d",
                probeFrame,int(game.screen),game.objective,game.slot,game.ammo[1],game.reload,int(game.stunt),
                character.position.x,character.position.y,character.position.z,int(character.grounded));
    }

    auto keyPressedOnce = [&](int key, bool& state) -> bool {
        bool down = glfwGetKey(window, key) == GLFW_PRESS;
        bool trig = down && !state;
        state = down;
        return trig;
    };

    if (street.active()) {
        auto pressed=[](ImGuiKey k){ return ImGui::IsKeyPressed(k,false); };
        StreetGame::Input b;
        game.saveNotice=std::max(0.f,game.saveNotice-dt);
        if(hasStreet && focused && !uiKbd && !io.WantTextInput && !game.paused() && pressed(ImGuiKey_F8)){
            destruction.finishDamage(scene);
            game.saveOk=destruction.saveLayout(scene);
            game.saveNotice=2.f;
        }
        b.pause=keyPressedOnce(GLFW_KEY_ESCAPE,m_escDown) || pad.options;
        b.map=hasStreet && (pad.map || pressed(ImGuiKey_M) || ImGui::IsMouseClicked(ImGuiMouseButton_Middle));
        b.guide=pressed(ImGuiKey_F6);
        b.cancel=pad.slide || pressed(ImGuiKey_Backspace);
        b.accept=pad.accept || pressed(ImGuiKey_Enter);
        b.up=pad.light || pressed(ImGuiKey_UpArrow) || pressed(ImGuiKey_W);
        b.down=pad.down || pressed(ImGuiKey_DownArrow) || pressed(ImGuiKey_S);
        b.wheel = !vehicles.isInVehicle() && (pad.wheel || glfwGetKey(window,GLFW_KEY_Q)==GLFW_PRESS);
        b.x=pad.selectorX; b.y=pad.selectorY;
        b.dx=io.MouseDelta.x; b.dy=io.MouseDelta.y;
        for(int i=0;i<StreetGame::choices;i++) if(pressed(ImGuiKey(ImGuiKey_1+i))) b.direct=i;
        const bool wasMenu=game.paused();
        if (game.navigate(b, hasStreet)) {
            character.firstPerson=false;
            scene.setCharacterVisible(character.skeletonId,true);
            exitPlayMode(window,cam,&scene,&physics);
            return;
        }
        if (wasMenu || game.paused()) {
            m_gait = {};
            gamepad.stop();
            m_firstMouse=true;
            m_spaceDown=glfwGetKey(window,GLFW_KEY_SPACE)==GLFW_PRESS;
            m_rDown=glfwGetKey(window,GLFW_KEY_R)==GLFW_PRESS;
            return;
        }
        pad.options=false;

    }

    if (!street.active() && keyPressedOnce(GLFW_KEY_ESCAPE, m_escDown)) {
        if (playMode || droneCursorLocked || cam.mode == CameraMode::Play) {
            playMode = false;
            droneCursorLocked = false;
            cam.setMode(CameraMode::Orbit);
            if (glfwRawMouseMotionSupported())
                glfwSetInputMode(window, GLFW_RAW_MOUSE_MOTION, GLFW_FALSE);
            glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
            m_firstMouse = true;
        }
    }

    if (keyPressedOnce(GLFW_KEY_F1, m_f1Down)) {
        exitPlayMode(window, cam, &scene, &physics);
        cam.setMode(CameraMode::Orbit);
    }
    if (keyPressedOnce(GLFW_KEY_F2, m_f2Down)) {
        if (street.active()) exitPlayMode(window, cam, &scene, &physics);
        cam.setMode(CameraMode::Drone);
        playMode = false;
        droneCursorLocked = false;
        if (glfwRawMouseMotionSupported())
            glfwSetInputMode(window, GLFW_RAW_MOUSE_MOTION, GLFW_FALSE);
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
        m_firstMouse = true;
    }
    // From the street / open-world editor, a view request should reveal the avatar first.
    // Consume that edge here so it cannot hide the character again this frame.
    const bool streetView = openWorld &&
        !playMode && !io.WantTextInput && (keyPressedOnce(GLFW_KEY_V, m_vDown) || pad.view);
    if (streetView) pad = {};
    if (keyPressedOnce(GLFW_KEY_F3, m_f3Down) || pad.options || streetView) {
        if (playMode) exitPlayMode(window, cam, &scene, &physics);
        else {
            enterPlayMode(window, cam, scene, physics, actions);
            if (street.active()) pad = {};
        }
        if (openWorld && !playMode) {
            if (character.firstPerson) scene.setCharacterVisible(character.skeletonId, true);
            return;
        }
    }

    if (scene.environment().allowTimeOfDayCycle && !io.WantTextInput && keyPressedOnce(GLFW_KEY_F9, m_f9Down)) {
        actions.cycleTimeOfDay = true;
    }

    if (keyPressedOnce(GLFW_KEY_TAB, m_tabDown) && !io.WantTextInput) {
        if (cam.mode == CameraMode::Drone) {
            droneCursorLocked = !droneCursorLocked;
            glfwSetInputMode(window, GLFW_CURSOR, droneCursorLocked ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
            if (glfwRawMouseMotionSupported())
                glfwSetInputMode(window, GLFW_RAW_MOUSE_MOTION, droneCursorLocked ? GLFW_TRUE : GLFW_FALSE);
        } else if (playMode) {
            exitPlayMode(window, cam, &scene, &physics);
        } else {
            enterPlayMode(window, cam, scene, physics, actions);
        }
        m_firstMouse = true;
    }

    if (!playMode && character.active && character.firstPerson) {
        character.firstPerson = false;
        scene.setCharacterVisible(character.skeletonId, true);
    }
    if (!playMode) doorPromptText.clear();
    scene.beginPropFrame();
    scene.setDoorOccupant(character.position, playMode && !vehicles.isDriving() ? character.capsuleRadius : 0.f);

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

    if (!street.active() && !uiKbd) {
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
        if (!street.active() && keyPressedOnce(GLFW_KEY_P, m_pDown)) physics.paused = !physics.paused;
        if (!street.active() && keyPressedOnce(GLFW_KEY_R, m_rDown)) actions.resetScene = true;
        if (keyPressedOnce(GLFW_KEY_F5, m_f5Down)) actions.reloadShaders = true;
        if (keyPressedOnce(GLFW_KEY_F12, m_f12Down)) actions.captureScreenshot = true;
        if (!playMode && keyPressedOnce(GLFW_KEY_C, m_cDown)) actions.autofocus = true;
        if (!street.active() && keyPressedOnce(GLFW_KEY_G, m_gDown)) launchProjectile(cam, scene, actions);
        if (!street.active() && keyPressedOnce(GLFW_KEY_F, m_fDown)) {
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

    const glm::vec3 eyeBefore=cam.position;
    if (!playMode && !uiMouse && !blockViewportLmbOrbit && !droneCursorLocked && !shift && !alt &&
        ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
        int w,h; glfwGetWindowSize(window,&w,&h);
        // Use the position carried by this input event, not a subsequent GLFW sample.
        const ImVec2 click=io.MouseClickedPos[0];
        if (w>0 && h>0 && click.x>=0 && click.y>=0 && click.x<w && click.y<h) {
            const float sy=.5f*cam.sensorHeightMm/std::max(10.f,cam.focalLengthMm);
            const float x=(2.f*click.x-w)/h, y=1.f-2.f*click.y/h+cam.lensShiftUpNdc;
            const auto dir=glm::normalize(cam.forward()+sy*(x*cam.right()+y*cam.up()));
            const auto hit=physics.raycast(scene,cam.position,dir,1000.f,true,nullptr,0,true,true);
            if (hit.hit && hit.distance>.08f) {
                auto pivot=hit.point;
                const auto& reg=scene.registry();
                if (reg.has<MeshRenderer>(hit.entity) && reg.has<Transform>(hit.entity)) {
                    const auto id=reg.get<MeshRenderer>(hit.entity).meshId;
                    if (id<scene.meshes().size()) {
                        const auto& mesh=scene.meshes()[id];
                        const auto M=reg.get<Transform>(hit.entity).matrix();
                        const auto center=glm::vec3(M*glm::vec4(.5f*(mesh.aabbMin+mesh.aabbMax),1.f));
                        // Compact objects pivot about their center. Large merged
                        // meshes (a street, wall or room) pivot at the click.
                        if (glm::distance(center,pivot)<std::min(2.f,.4f*hit.distance)) pivot=center;
                    }
                }
                cam.setMode(CameraMode::Orbit);
                cam.orbitTarget=cam.targetOrbitPoint=pivot;
                cam.targetOrbitDist=cam.orbitDistance=glm::distance(eyeBefore,pivot);
                cam.focusDistance=hit.distance;
                const auto offset=(eyeBefore-pivot)/cam.orbitDistance;
                cam.orbitYawDeg=cam.targetOrbitYawDeg=glm::degrees(std::atan2(offset.x,offset.z));
                cam.orbitPitchDeg=cam.targetOrbitPitchDeg=glm::degrees(std::asin(std::clamp(offset.y,-1.f,1.f)));
                dx=dy=0.f;
                cam.markMoved();
                AETHER_INFO("Camera","Orbit pivot %.4f %.4f %.4f, distance %.4f",pivot.x,pivot.y,pivot.z,cam.orbitDistance);
            }
        }
    }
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
    // 3. PLAYABLE CHARACTER MODE (3rd/1st-Person WASD + Sprint + Jump + Wave + Flashlight + Vehicles + Destruction)
    else {
        if (playMode) {
            auto sectionStart=street_perf::enabled ? street_perf::Clock::now() : street_perf::Clock::time_point{};
            auto timed=[&](const char* section){
                if(!street_perf::enabled)return;
                auto end=street_perf::Clock::now();
                street_perf::append(section,street_perf::elapsed(sectionStart,end));
                sectionStart=end;
            };
            character.setWorldSystems(&destruction, &vehicles, (street.active() && hasStreet) ? &people : nullptr);
            destruction.focus(character.position);
            if(street.active() && hasStreet) people.tick(scene,physics,vehicles,character.position,std::clamp(dt,0.f,.08f));
            timed("residents");
            if(street.active() && hasStreet) props.simulate(scene,physics,std::clamp(dt,0.f,.08f));
            character.setWeaponAmmoEmpty(game.slot == 3 && game.ammo[3] == 0);

            static const bool workerEnabled=!aether::envCStr("IV_SERIAL_TRAFFIC") && !street_perf::baseline;
            const bool wasSeated = vehicles.isInVehicle();
            const auto* tripCar=wasSeated?vehicles.activeVehicle():nullptr;
            const glm::vec3 tripPos=tripCar?glm::vec3(tripCar->x,tripCar->baseY+tripCar->h,tripCar->z):character.position;
            const auto kind=tripCar?int(tripCar->profile.kind):-1;
            const auto tripSpeed=tripCar?std::hypot(tripCar->vx,tripCar->vz):0.f;
            const float damage=tripCar?tripCar->damage01:0.f;
            const bool wasDriving=vehicles.isDriving();
            auto trip=[&]{
                if(!street.active() || !hasStreet) return;
                if(courier.tick(std::clamp(dt,0.f,.1f),tripPos.x,tripPos.y,tripPos.z,
                    wasSeated,wasDriving,kind,tripSpeed,damage,game.down)){
                    const auto layout=street_save::path();
                    if(!layout.empty()) courier.save(layout.parent_path()/"courier.txt");
                }
            };
            if(street.active() && hasStreet){
                if(focused && !io.WantTextInput && ImGui::IsKeyPressed(ImGuiKey_F7,false)) courier.toggle();
                if(!wasSeated)trip();
            }
            if (vehicles.isInVehicle()) {
                if (street.active()) footTrial.tick({},0,0,false,false);
                if (!m_wasInVehicle) {
                    character.hideWeaponsAndOpticForVehicle(scene);
                    m_wasInVehicle = true;
                }
                const bool kbdOk = !io.WantTextInput;
                m_gait = {};
                m_strikeTime = 0;
                if ((kbdOk && keyPressedOnce(GLFW_KEY_F, m_fDown)) || pad.enter) {
                    vehicles.tryToggleEnterExit(character.position, character.charYawRad, scene, physics, character.weaponAudio());
                }
                if ((kbdOk && keyPressedOnce(GLFW_KEY_V, m_vDown)) || pad.view) {
                    vehicleCockpitView = !vehicleCockpitView;
                }
                VehicleInput vin{};
                if (kbdOk) {
                    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS) vin.throttle = 1.0f;
                    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS) vin.brake = 1.0f;
                    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS) vin.steer += 1.0f;
                    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) vin.steer -= 1.0f;
                    vin.handbrake = (glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS);
                    vin.indicator = ImGui::IsKeyPressed(ImGuiKey_Comma,false) ? 1 :
                        ImGui::IsKeyPressed(ImGuiKey_Period,false) ? 2 :
                        ImGui::IsKeyPressed(ImGuiKey_Slash,false) ? 3 : 0;
                    vin.toggleManual = ImGui::IsKeyPressed(ImGuiKey_N,false);
                    vin.shift = int(ImGui::IsKeyPressed(ImGuiKey_RightBracket,false))
                              - int(ImGui::IsKeyPressed(ImGuiKey_LeftBracket,false));
                    vin.toggleTrial = keyPressedOnce(GLFW_KEY_T, m_trialDown);
                    vin.cycleHandling = keyPressedOnce(GLFW_KEY_G, m_driveModeDown);
                    vin.toggleLightsOrLock = keyPressedOnce(GLFW_KEY_B, m_bDown);
                    vin.horn = (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS);
                    vin.toggleLights=keyPressedOnce(GLFW_KEY_H,m_hDown) || ImGui::IsKeyPressed(ImGuiKey_L,false);
                }
                vin.throttle = std::max(vin.throttle, pad.accelerator);
                vin.brake = std::max(vin.brake, pad.brake);
                if (pad.crouch) {
                    if (pad.parkour) vin.indicator=1;
                    if (pad.light) vin.indicator=2;
                    if (pad.down) vin.indicator=3;
                } else vin.cycleHandling |= pad.parkour;
                vin.steer = std::clamp(vin.steer - pad.right, -1.0f, 1.0f);
                vin.toggleManual |= pad.toggleManual;
                vin.shift = std::clamp(vin.shift+int(pad.shiftUp)-int(pad.shiftDown),-1,1);
                vin.toggleTrial |= pad.down && !pad.crouch;
                vin.handbrake |= pad.stunt; // R1 held, independent of gear changes
                vin.toggleLights |= pad.light && !pad.crouch;
                vin.toggleLightsOrLock |= pad.interact;
                vin.lookBack = pad.rear || (kbdOk && glfwGetKey(window, GLFW_KEY_C)==GLFW_PRESS);
                if (pad.stickSprint) vin.horn = true;
                if (featureDriveGas) { vin.throttle = 0.82f; vin.steer = 0.14f; }

                if (featureDrive && aether::envCStr("IV_LAMP_VIEW")) {
                    vin={};
                    if(featureFrame==14) {
                        vin.toggleLights=true;
                        vin.indicator=std::atoi(aether::envCStr("IV_LAMP_VIEW"));
                    }
                    if(aether::envCStr("IV_LAMP_STOP")) { vin.brake=1.f; vin.handbrake=true; }
                }
                if (featureDrive && aether::envCStr("CYBR_TEST_DRIFT")) {
                    static float sinceTurn = -1.f;
                    if (featureFrame == 2) sinceTurn = -1.f;
                    if (const auto* car = vehicles.activeVehicle()) {
                        if (sinceTurn < 0.f && car->vz >= 15.f) sinceTurn = 0.f;
                        vin.throttle = 1.f;
                        vin.steer = sinceTurn < 0.f ? 0.f : sinceTurn < .34f ? .7f : -.12f;
                        vin.handbrake = sinceTurn >= .08f && sinceTurn < .30f;
                        if (featureFrame % 10 == 0)
                            std::fprintf(stderr, "[DriftCheck] %d t=%.2f fwd=%.2f lat=%.2f scrub=%.3f xz=%.1f,%.1f\n",
                                featureFrame,sinceTurn,car->vz,car->vx,car->tireScrub,car->x,car->z);
                        if (sinceTurn >= 0.f) sinceTurn += dt;
                    }
                }
                const f32 orbYaw   = vin.lookBack ? 0.f : -(dx * cam.mouseSensitivity + pad.yaw) * 0.01745329f;
                const f32 orbPitch = vin.lookBack ? 0.f : (dy * cam.mouseSensitivity + pad.pitch) * 0.01745329f;
                timed("driveControl");
                VehicleWorker::step([&]{
                    vehicles.update(scene, physics, character.weaponAudio(), &destruction, vin, cam,
                                character.position, character.charYawRad, vehicleCockpitView, orbYaw, orbPitch, dt);
                },trip,workerEnabled);
                timed("vehicle");
                if (const auto* av = vehicles.activeVehicle()) {
                    gamepad.road(av->suspensionDelta,av->tireScrub,dt);
                    character.syncVehicleDriverAvatar(
                        scene, av->currentWorldMatrix, glm::vec3(av->currentInvWorldMatrix*glm::vec4(character.position,1.f)),
                        av->steerPivotLocal, av->profile.steeringTiltRad, av->steerWheelAngle,
                        vehicles.isDriverHidden(vehicleCockpitView),vehicles.seatedWeight(),av->profile.kind==4);
                }
                destruction.step(scene, physics, dt, &character.weaponAudio()); timed("damageAndPose");
                doorPromptText = vehicles.buildPrompt(character.position);

                if (!vehicles.isInVehicle()) {
                    // Cleanly transitioned back on foot -> restore ragdoll & avatar at safe exit point!
                    character.teleportTo(scene, character.position, character.charYawRad);
                    m_wasInVehicle = false;
                }
                m_lmbDown = lmb;
                m_rmbDown = rmb;
                return;
            }

            if (character.active) {
                CharacterInput ci{};
                ci.lookDeltaYawDeg   = dx * cam.mouseSensitivity;
                ci.lookDeltaPitchDeg = dy * cam.mouseSensitivity;
                if (!io.WantTextInput && (street.active() || !uiKbd)) {
                    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS)    ci.moveForward += 1.0f;
                    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS)  ci.moveForward -= 1.0f;
                    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) ci.moveRight   += 1.0f;
                    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS)  ci.moveRight   -= 1.0f;
                    ci.sprint            = shift;
                    ci.jumpPressed       = keyPressedOnce(GLFW_KEY_SPACE, m_spaceDown);
                    ci.slidePressed      = keyPressedOnce(GLFW_KEY_LEFT_CONTROL, m_ctrlDown)
                                        || keyPressedOnce(GLFW_KEY_C, m_cDown);
                    ci.crouchHeld        = (glfwGetKey(window, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS)
                                        || (glfwGetKey(window, GLFW_KEY_C) == GLFW_PRESS);
                    ci.wavePressed       = keyPressedOnce(GLFW_KEY_E, m_eDown) || pad.interact;
                    if (street.active() && ImGui::IsKeyPressed(ImGuiKey_L,false)) actions.toggleFlashlight = true;
                    ci.toggleFirstPerson = keyPressedOnce(GLFW_KEY_V, m_vDown);
                    ci.swapShoulder      = keyPressedOnce(GLFW_KEY_X, m_xDown);
                    ci.toggleOpticZoom   = keyPressedOnce(GLFW_KEY_B, m_bDown);
                    if (keyPressedOnce(GLFW_KEY_CAPS_LOCK, m_capsDown)) {
                        autoSprint = !autoSprint;
                        AETHER_INFO("Play", "Auto-Sprint %s", autoSprint ? "ON (Alt=Walk, Shift=Instant Sprint)" : "OFF (Shift=Sprint)");
                    }
                    ci.shovePressed      = keyPressedOnce(GLFW_KEY_J, m_jDown);
                    ci.knockdownPressed  = keyPressedOnce(GLFW_KEY_K, m_kDown);
                    ci.toggleRagdoll     = keyPressedOnce(GLFW_KEY_T, m_tDown);
                    ci.toggleZeroRoot    = keyPressedOnce(GLFW_KEY_U, m_uDown);
                    ci.toggleStrafeLock  = keyPressedOnce(GLFW_KEY_N, m_nDown);
                    ci.toggleParkour     = keyPressedOnce(GLFW_KEY_H, m_hDown);
                }
                if (testWalk && !probe && !cameraProbe && !momentumProbe && !featureProbe) ci.moveForward = 1.f;
                play::Frame frame{ci.moveRight + pad.right, ci.moveForward + pad.forward,
                                  ci.lookDeltaYawDeg + pad.yaw, ci.lookDeltaPitchDeg + pad.pitch};
                frame.pressed = (pad.jump ? play::Jump : 0u) | (pad.view ? play::View : 0u)
                    | (pad.slide ? play::Slide : 0u) | (pad.light ? play::Light : 0u)
                    | (pad.wave ? play::Wave : 0u) | (pad.parkour ? play::Parkour : 0u);
                frame.held = (pad.sprint ? play::Sprint : 0u) | (pad.crouch ? play::Crouch : 0u);
                if (hasStreet) {
                    frame = live.evaluate(frame, streetPlayRules);
                    character.walkSpeed = frame.walk;
                    character.sprintSpeed = frame.sprint;
                    character.springArmDist = frame.arm;
                    character.eyeClearance = frame.clearance;
                    gamepad.liveGain = frame.rumble;
                } else {
                    streetPlayRules(play::abi, &frame);
                    if (openWorld) {
                        character.walkSpeed = frame.walk;
                        character.sprintSpeed = frame.sprint;
                        character.springArmDist = frame.arm;
                        character.eyeClearance = frame.clearance;
                        gamepad.liveGain = frame.rumble;
                    }
                }
                ci.moveRight = frame.right;
                ci.moveForward = frame.forward;
                ci.lookDeltaYawDeg = frame.yaw * frame.lookScale;
                ci.lookDeltaPitchDeg = frame.pitch * frame.lookScale;
                ci.jumpPressed |= bool(frame.actions & play::Jump);
                ci.sprint |= bool(frame.actions & play::Sprint);
                ci.slidePressed |= bool(frame.actions & play::Slide);
                ci.crouchHeld |= bool(frame.actions & play::Crouch);
                ci.wavePressed |= bool(frame.actions & play::Wave);
                ci.toggleFirstPerson |= bool(frame.actions & play::View);
                ci.toggleParkour |= bool(frame.actions & play::Parkour);
                if (frame.actions & play::Light) {
                    if (street.active() && pad.aim && game.slot==1) ci.toggleOpticZoom=true;
                    else actions.toggleFlashlight = true;
                }
                if (street.active() && pad.aim && pad.parkour) { ci.swapShoulder=true; ci.toggleParkour=false; }

                const bool enter = vehicles.hasVehicles() && (keyPressedOnce(GLFW_KEY_F,m_fDown) || pad.enter);
                if (!io.WantTextInput && (street.active() || !uiKbd)) {
                    const std::string vehPrompt = vehicles.hasVehicles() ? vehicles.buildPrompt(character.position) : std::string{};
                    bool enteredCar = false;
                    if (vehicles.hasVehicles() && !vehPrompt.empty() && enter && (!street.active() || !hasStreet || (props.sitting<0 && props.held<0))) {
                        if (vehicles.tryToggleEnterExit(character.position, character.charYawRad, scene, physics, character.weaponAudio())) {
                            character.hideWeaponsAndOpticForVehicle(scene);
                            m_wasInVehicle = true;
                            ci.wavePressed = false;
                            enteredCar = true;
                            game.interrupt();
                            game.bufferedStunt=StreetGame::None;
                            game.stunt=StreetGame::None;
                        }
                    }
                    if (!enteredCar) {
                        const i32 nearDoor = scene.findNearestInteractiveDoor(character.position, cam.forward(), 2.45f);
                        if(street.active() && hasStreet && props.interact(scene,physics,character.position,cam.forward(),ci,lmb||pad.fire,
                           game.slot==0 && game.stunt==StreetGame::None && !character.ragdollTelemetry().isKo,dt,doorPromptText)){
                            ci.wavePressed=false;
                            if(props.sitting>=0) ci.jumpPressed=ci.slidePressed=false;
                        } else if (street.active() && hasStreet && vehPrompt.empty() &&
                            destruction.furniture(scene,physics,character.position,cam.forward(),ci.wavePressed,dt)){
                            doorPromptText="[E / D-right]  Push chair    [Crouch + use]  Sit";
                            ci.wavePressed=false;
                        } else if (!vehPrompt.empty() && nearDoor < 0) {
                            doorPromptText = vehPrompt;
                        } else if (nearDoor >= 0) {
                            const auto& d = scene.interactiveDoors()[static_cast<std::size_t>(nearDoor)];
                            const bool isOpen = (d.target01 > 0.5f);
                            doorPromptText = std::string("[E / D-right]  ")
                                           + (isOpen ? "Close " : (d.kind == Scene::DoorKind::Sliding ? "Slide " : "Open "))
                                           + d.label;
                            if (ci.wavePressed) {
                                bool isSliding = false, opening = false;
                                if (scene.toggleInteractiveDoor(static_cast<u32>(nearDoor), isSliding, opening)) {
                                    if(street.active() && !game.slot && game.stunt==StreetGame::None) {
                                        game.door=nearDoor;
                                        game.reach=0;
                                    }
                                    if (isSliding) character.playDoorSlideAudio(opening);
                                    else character.playDoorHingeAudio(opening);
                                    ci.wavePressed = false;
                                }
                            }
                        } else {
                            doorPromptText.clear();
                        }
                        const glm::vec3 camF = glm::normalize(glm::vec3(cam.forward().x, 0.0f, cam.forward().z) + glm::vec3(0.0f, 0.0f, 1e-6f));
                        const glm::vec3 camR(camF.z, 0.0f, -camF.x);
                        const glm::vec3 intentW = camF * ci.moveForward - camR * ci.moveRight;
                        scene.pushInteractiveDoorsWithCapsule(character.position, character.velocity, character.capsuleRadius, intentW);
                    }
                }

                if (street.active()) {
                    const bool walk = (alt && !ci.jumpPressed) || (ci.crouchHeld && !ci.slidePressed);
                    const auto gait = m_gait.update(dt,std::hypot(ci.moveForward,ci.moveRight),
                        pad.run,pad.leftClick,autoSprint,walk);
                    ci.cruiseRun = gait.run;
                    ci.sprint = !walk && (ci.sprint || gait.sprint);
                }
                if (street.active()) {
                    using G=StreetGame;
                    using Action=cybr::motion::TacticalAction;
                    const float step=std::clamp(dt,0.f,.05f);
                    const bool fire=lmb || pad.fire;
                    const auto tel=character.ragdollTelemetry();
                    const bool canReloadNow = !tel.isAirborne && !tel.isKo && !tel.isGetup && !tel.isSliding && tel.parkourMode.empty();
                    const bool refill=keyPressedOnce(GLFW_KEY_R,m_rDown) || pad.reload;
                    const bool unavailable=tel.isKo || tel.isGetup || vehicles.isInVehicle();
                    const bool cancelStrike=unavailable || tel.isAirborne || tel.isSliding || game.reload ||
                        ci.jumpPressed || ci.crouchHeld || game.stunt!=G::None || game.door>=0;
                    if(cancelStrike) m_strikeTime=0;
                    else if(m_strikeTime<=0 && (pad.combat ||
                             ImGui::IsKeyPressed(ImGuiKey_Z,false))) m_strikeTime=.64f;
                    if(unavailable) game.interrupt();
                    auto events=game.tick(step,fire && !unavailable && m_strikeTime<=0,refill && !unavailable && m_strikeTime<=0,
                                          canReloadNow && !unavailable,ci.sprint && !pad.aim && !rmb && ci.moveForward>.5f);
                    if(unavailable) game.blockFire=true;
                    if(events.empty) character.playDryFireAudio();
                    if(events.started) character.playReloadAudio(0);
                    if(events.inserted) character.playReloadAudio(1);
                    if(events.finished) character.playReloadAudio(2);
                    if(game.door>=0) {
                        const auto& doors=scene.interactiveDoors();
                        game.reach+=step/.46f;
                        if(size_t(game.door)>=doors.size() || game.reach>=1 || !canReloadNow ||
                           game.slot || game.stunt!=G::None || ci.jumpPressed || ci.crouchHeld) {
                            game.door=-1;
                        } else {
                            const auto anchor=doors[game.door].interactAnchorWorld;
                            const auto delta=anchor-character.position;
                            const float range=std::hypot(delta.x,delta.z);
                            if(range>.98f || range<.04f || delta.y<.42f || delta.y>1.75f) game.door=-1;
                            else {
                                ci.hasInteractTarget=true;
                                ci.interactTargetW=anchor;
                                ci.interactYawRad=std::atan2(delta.x,delta.z);
                                ci.tacticalAction=Action::TerminalInteract;
                                ci.actionPhase01=game.reach;
                                ci.cruiseRun=ci.sprint=false;
                            }
                        }
                    }
                    if (game.slot && !game.propsLoaded) {
                        auto count=scene.meshes().size();
                        scene.ensureActionWeaponProps();
                        game.propsLoaded=true;
                        if(scene.meshes().size()!=count) actions.sceneGeometryAdded=actions.sceneMutated=true;
                        AETHER_INFO("Street","Action art loaded: %zu meshes",scene.meshes().size()-count);
                    }
                    if (scene.selectStreetArt(game.art)) {
                        character.invalidatePropArt();
                        actions.sceneMutated=true;
                    }
                    if (game.art!=scene.streetArt()) game.equip(1);
                    if ((alt || pad.stunt) && ci.jumpPressed) {
                        ci.jumpPressed=false;
                        const bool side=std::abs(ci.moveRight)>.35f && std::abs(ci.moveRight)>=std::abs(ci.moveForward);
                        game.bufferedStunt=side?(ci.moveRight<0?G::Left:G::Right):ci.moveForward>.35f?G::Front:G::Back;
                        game.stuntBuffer=.24f;
                    }
                    // Walking and running have frames without foot pressure. Validate
                    // nearby ground directly and buffer inputs through a landing.
                    if (game.bufferedStunt!=G::None && game.stunt==G::None &&
                        !tel.isAirborne && !tel.isKo && !tel.isGetup && !tel.isSliding &&
                        tel.parkourMode.empty() && !game.reload && character.isRagdollRunning()) {
                        const auto next=game.bufferedStunt;
                        const auto start=character.position;
                        const glm::vec3 up(0,1,0);
                        auto footing=[&](glm::vec3 from,float depth) {
                            int rays=0;
                            auto hit=G::flipSupport(from,depth,[&](glm::vec3 p,float range) {
                                ++rays;
                                return physics.raycast(scene,p,-up,range,true);
                            });
                            if(probe && rays>1) AETHER_INFO("Agent","Footprint support %d",int(hit.hit));
                            return hit;
                        };
                        auto support=footing(start+up*.36f,.68f);
                        if (support.hit && support.normal.y>.68f) {
                            const float yaw=character.charYawRad;
                            const glm::vec3 f(std::sin(yaw),0,std::cos(yaw)), r(-f.z,0,f.x);
                            const bool side=next==G::Left || next==G::Right;
                            // Preserve world momentum independently of the spin axis.
                            // A standing flip needs its own small directional launch.
                            glm::vec3 velocity(character.velocity.x,0,character.velocity.z);
                            const float speed=glm::length(velocity);
                            if (speed<.55f) velocity=side?r*(next==G::Right?1.30f:-1.30f):f*(next==G::Front?1.2f:-.45f);
                            else if(speed>character.sprintSpeed) velocity*=character.sprintSpeed/speed;
                            const auto origin=support.point;
                            auto tryPath=[&](float fraction) {
                                const auto offset=velocity*(float(cybr::motion::flip::duration)*fraction);
                                auto land=footing(origin+offset+up*.50f,1.10f);
                                if(!land.hit || land.normal.y<=.68f || land.distance<.18f) return false;
                                const float rise=land.point.y-origin.y;
                                // Require actual push-off and touchdown support. The
                                // middle of the arc can span a curb, step or gap.
                                for(float t:{.18f,.78f}) {
                                    const auto base=origin+t*offset+up*(t>.5f?rise:0.f);
                                    const auto foot=footing(base+up*.32f,.59f);
                                    if(!foot.hit || foot.normal.y<=.68f || foot.distance<.16f) return false;
                                }
                                glm::vec3 previous=origin;
                                for(float t:{.18f,.28f,.38f,.48f,.58f,.68f,.78f,1.f}) {
                                    const auto point=origin+t*offset+up*float(cybr::motion::flip::lift(t,rise));
                                    for(float h:{.50f,1.03f,1.56f}) {
                                        const auto center=up*h;
                                        if(physics.sweepCamera(scene,previous+center,point+center,.34f).hit) return false;
                                    }
                                    previous=point;
                                }
                                game.stuntEndX=land.point.x;
                                game.stuntEndY=land.point.y;
                                game.stuntEndZ=land.point.z;
                                return true;
                            };
                            if (tryPath(1.f) || tryPath(.55f) || tryPath(0.f)) {
                                game.stunt=next; game.stuntTime=0; game.yaw=yaw;
                                game.denied=0;
                                gamepad.play(Feedback::Jump);
                            } else {
                                if(probe) AETHER_INFO("Agent","Stunt path obstructed");
                                game.denied=1;
                            }
                            game.bufferedStunt=G::None;
                        }
                    }
                    if (game.bufferedStunt!=G::None && (game.stuntBuffer-=step)<=0) {
                        if(probe) AETHER_INFO("Agent","Stunt buffer expired mode=%s airborne=%d grounded=%d",
                            tel.parkourMode.c_str(),int(tel.isAirborne),int(character.grounded));
                        game.bufferedStunt=G::None;
                        game.denied=1;
                    }
                    game.aiming=false;
                    if(game.stunt!=G::None) {
                        const auto lookX=ci.lookDeltaYawDeg, lookY=ci.lookDeltaPitchDeg;
                        const bool view=ci.toggleFirstPerson;
                        ci={};
                        ci.lookDeltaYawDeg=lookX; ci.lookDeltaPitchDeg=lookY;
                        ci.toggleFirstPerson=view;
                        ci.strafeLock=ci.hasAimYawOverride=ci.suppressAutoParkour=true;
                        ci.aimYawOverrideRad=game.yaw;
                        ci.camZoomBias=.35f;
                        ci.tacticalAction=game.stunt==G::Back?Action::AcroBackFlip:
                            game.stunt==G::Front?Action::AcroFrontFlip:Action::AcroSideCartwheel;
                        ci.interactYawRad=game.stunt==G::Left?-1.f:1.f;
                        ci.hasInteractTarget=true;
                        ci.interactTargetW={game.stuntEndX,game.stuntEndY,game.stuntEndZ};
                        game.stuntTime+=step;
                        ci.actionPhase01=std::min(1.f,game.stuntTime/float(cybr::motion::flip::duration));
                        if(ci.actionPhase01>=1 || tel.isKo) game.stunt=G::None;
                    } else if(m_strikeTime>0) {
                        const float before=m_strikeTime;
                        m_strikeTime=std::max(0.f,before-step);
                        ci.tacticalAction=Action::MeleeStrike;
                        ci.actionPhase01=1.f-m_strikeTime/.64f;
                        ci.strafeLock=ci.suppressAutoParkour=true;
                        ci.cruiseRun=ci.sprint=false;
                        ci.meleeSmashPulse=before>.35f && m_strikeTime<=.35f;
                        ci.weaponType=u8(game.slot);
                    } else if(game.slot) {
                        ci.wavePressed=false;
                        ci.weaponType=u8(game.slot);
                        ci.weaponAds=game.aiming=(pad.aim || rmb) && !game.reload && !unavailable;
                        ci.weaponFire=((fire && !game.blockFire) || game.queuedTap>0) && !game.reload && game.ammo[game.slot]>0 && !unavailable;
                        if (game.aiming || ci.weaponFire) m_combatStrafeTimer = 0.75f;
                        else m_combatStrafeTimer = std::max(0.0f, m_combatStrafeTimer - step);
                        ci.strafeLock = game.aiming || character.firstPerson || (m_combatStrafeTimer > 0.0f);
                        ci.weaponAimPitch=character.camPitchRad;
                        if(game.aiming && pad.aimView) ci.toggleFirstPerson=true;
                        if(game.aiming) {
                            const f32 sensMult = (character.firstPerson && game.slot == 1 && character.opticMagnified()) ? 0.36f : 0.56f;
                            ci.lookDeltaPitchDeg *= sensMult; ci.lookDeltaYawDeg *= sensMult;
                            ci.camZoomBias=-.55f; ci.sprint=false; ci.cruiseRun=false;
                        } else if (ci.weaponFire || game.reload > 0.f) {
                            ci.sprint = false;
                        }
                        if(game.reload) {
                            ci.tacticalAction=Action::ReloadWeapon;
                            ci.actionPhase01=std::clamp(1-game.reload/game.reloadDuration,0.f,1.f);
                        }
                    }
                }
                if (!vehicles.isInVehicle()) {
                    if(street.active() && hasStreet) props.pose(scene,physics,character.position,cam.forward(),ci,std::clamp(dt,0.f,.08f));
                    const bool westTest=testWalk && street_perf::enabled && aether::envCStr("IV_WEST_INTERIOR");
                    if(westTest){
                        ci.moveForward=character.position.x>84.1f?.55f:0.f;
                        ci.sprint=ci.cruiseRun=false;
                    }
                    character.step(scene,physics,cam,ci,dt);
                    if(westTest){
                        auto p=character.position;
                        street_perf::append("westInside",p.x>78.68f && p.x<86.98f && p.y>-.33f && p.y<.25f && p.z>1.80f && p.z<11.02f);
                        street_perf::append("westX",p.x);
                    }
                    if(vehicles.hasVehicles() && !character.useActiveRagdoll)
                        vehicles.resolveCharacterCollision(character.position,character.velocity,character.capsuleRadius);
                    if (street.active()) {
                        const auto pos=character.position;
                        const auto forward=cam.forward();
                        const bool toggle=(!io.WantTextInput && ImGui::IsKeyPressed(ImGuiKey_Y,false)) || pad.down;
                        // Worker exclusively owns mutable world state until
                        // join. Only the trial recorder uses the value snapshot.
                        auto runTraffic=[&] {
                            vehicles.update(scene,physics,character.weaponAudio(),&destruction,VehicleInput{},cam,
                                        character.position, character.charYawRad, false, 0.0f, 0.0f, dt);
                        };
                        timed("footControl");
                        VehicleWorker::step(runTraffic,[&]{
                        footTrial.tick({pos.x,pos.y,pos.z},std::atan2(forward.x,forward.z),
                                       dt,toggle,true,true);
                        if(footTrial.dirty) {
                            footTrial.dirty=false;
                            const auto file=handling::trialFile(3);
                            if(!file.empty()) footTrial.saveFailed=!handling::saveTrial(file,footTrial);
                        }
                        },workerEnabled && !vehicles.vehicles().empty());
                        timed("vehicle");
                        destruction.step(scene, physics, dt, &character.weaponAudio()); timed("damageAndPose");
                    } else if (vehicles.hasVehicles()) {
                        vehicles.update(scene, physics, character.weaponAudio(), &destruction, VehicleInput{}, cam,
                                        character.position, character.charYawRad, false, 0.0f, 0.0f, dt);
                        destruction.step(scene, physics, dt, &character.weaponAudio());
                    }
                }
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
            if (!street.active() && !vehicles.isInVehicle() && lmb && !m_lmbDown) {
                launchProjectile(cam, scene, actions);
            }

            // RMB: Spring-grab physics objects
            if (!street.active() && !vehicles.isInVehicle() && rmb && !m_rmbDown) {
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

    if (!playMode && (cam.mode==CameraMode::Orbit || cam.mode==CameraMode::Drone)
        && glm::distance(eyeBefore,cam.position)>1e-6f) {
        int width,height; glfwGetFramebufferSize(window,&width,&height);
        const float aspect=float(width)/std::max(1,height);
        const float half=.5f*cam.sensorHeightMm/std::max(cam.focalLengthMm,10.f);
        const float reach=1.f+std::abs(cam.lensShiftUpNdc);
        const float radius=.014f+.05f*std::sqrt(1.f+half*half*(aspect*aspect+reach*reach));
        auto from=eyeBefore,goal=cam.position;
        bool stopped=false;
        for(int pass=0;pass<3;++pass) {
            auto hit=physics.sweepCamera(scene,from,goal,radius);
            if(!hit.hit){from=goal;break;}
            stopped=true;
            from+=glm::normalize(goal-from)*std::max(0.f,hit.distance-.001f);
            goal-=hit.normal*std::min(0.f,glm::dot(goal-from,hit.normal));
            cam.droneVelocity-=hit.normal*std::min(0.f,glm::dot(cam.droneVelocity,hit.normal));
        }
        if(stopped) {
            cam.position=from;
            if(cam.mode==CameraMode::Orbit) {
                const auto v=from-cam.orbitTarget;
                const float distance=glm::length(v);
                if(distance>.05f && std::abs(v.y)<.996f*distance) {
                    cam.targetOrbitDist=cam.orbitDistance=distance;
                    cam.orbitYawDeg=cam.targetOrbitYawDeg=glm::degrees(std::atan2(v.x,v.z));
                    cam.orbitPitchDeg=cam.targetOrbitPitchDeg=glm::degrees(std::asin(v.y/distance));
                    cam.yawDeg=glm::degrees(std::atan2(-v.z,-v.x));
                    cam.pitchDeg=-cam.orbitPitchDeg;
                    cam.focusDistance=distance;
                } else {
                    cam.orbitTarget=from+cam.forward()*cam.orbitDistance;
                }
                cam.targetOrbitPoint=cam.orbitTarget;
            }
            cam.markMoved();
        }
    }
    m_lmbDown = lmb;
    m_rmbDown = rmb;
}

} // namespace aether
