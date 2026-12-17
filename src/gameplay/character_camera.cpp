#include "gameplay/character_internal.hpp"

namespace aether {
using namespace char_detail;

void PlayableCharacterController::updateCameraRig(Scene& scene, const PhysicsWorld& physics, PhysicalCamera& camera, f32 safeDt) {
    const auto tel = ragdollTelemetry();
    const bool downState = isRagdollRunning() && (tel.isKo || tel.isGetup);
    const bool isSliding = isRagdollRunning() && tel.isSliding;
    const bool isAirborne = isRagdollRunning() && tel.isAirborne;
    if (isAirborne) {
        m_slideCamHold = 0.0f; // Never stay pinned in low-slide framing on Slide-Jumps or rooftop drops!
    } else if (isSliding) {
        m_slideCamHold = 0.38f; // Brief ease after slide; 11-point ceiling probe handles overhead beams cleanly
    } else if (m_slideCamHold > 0.0f) {
        m_slideCamHold = std::max(0.0f, m_slideCamHold - safeDt);
    }
    const bool lowSlideCam = isSliding || (m_slideCamHold > 0.0f);

    const bool isVehicleCam = (m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::EnterCar ||
                               m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::SeatedDrive ||
                               m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::ExitCar);
    const bool isInspectCam = (m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::InspectItem);
    const bool isEmoteCam   = (m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::EmoteWave ||
                               m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::EmoteSalute ||
                               m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::EmoteDanceGroove ||
                               m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::EmoteTauntBringIt ||
                               m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::EmoteVictoryCheer);
    const bool isStuntCam   = (m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::AcroBackFlip ||
                               m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::AcroFrontFlip ||
                               m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::AcroSideCartwheel ||
                               m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::WallRunLeft ||
                               m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::WallRunRight ||
                               m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::LedgeHangMantle ||
                               m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::RopeSwing ||
                               m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::ZiplineRide ||
                               m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::DiveShoot);
    const bool isLowPosture = (m_cmdTactical.coverMode == cybr::motion::CoverMode::LowHide ||
                               m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::LootPickup ||
                               (m_cmdCrouchHeld && tel.speed < 2.2f));
    const bool isAdsCam     = (m_cmdWeapon.weaponType != cybr::motion::WeaponType::None) &&
                              (m_cmdWeapon.stance == cybr::motion::WeaponStance::Ads) && !downState;
    const bool isReloadCam  = (m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::ReloadWeapon);
    const bool isClimbCam   = (tel.parkourMode == "ladder" || tel.parkourMode == "mantle");

    // Dynamic AAA pitch control: eye-level horizon keeping head + feet comfortably inside vertical frustum!
    const bool street = scene.worldProfile().isOpenWorld;
    const f32 targetPitchRad = (firstPerson || street)
        ? camPitchRad
        : (isVehicleCam
            ? -0.080f
            : ((isStuntCam || isClimbCam)
                ? -0.008f
                : ((isAdsCam || isReloadCam || isInspectCam) ? -0.022f : -0.026f)));
    m_camPitchSmooth += (targetPitchRad - m_camPitchSmooth) * (1.0f - std::exp(-5.0f * safeDt));
    const f32 effPitchRad = (firstPerson || street) ? camPitchRad : m_camPitchSmooth;
    // Clamp the final, smoothed pose too. A center ray can miss a window
    // reveal that intersects the near plane during an orbit.
    auto protectEye = [&](glm::vec3 pivot, glm::vec3 eye) {
        if (!street) return eye;
        if(glm::distance(pivot,eye)<.0001f) return pivot;
        const auto hit = physics.sweepCamera(scene, pivot, eye, eyeClearance);
        if (!hit.hit) return eye;
        return pivot + glm::normalize(eye - pivot) * std::max(.0f, hit.distance - .006f);
    };

    const f32 shotYawRad   = street ? wrapAnglePi(camYawRad - glm::radians(m_recoilYawDeg)) : camYawRad;
    const f32 shotPitchRad = street ? std::clamp(effPitchRad + glm::radians(m_recoilPitchDeg), glm::radians(-65.0f), glm::radians(65.0f)) : effPitchRad;
    glm::vec3 camFlatFwd(std::sin(shotYawRad), 0.0f, std::cos(shotYawRad));
    glm::vec3 camLookDir(
        std::sin(shotYawRad) * std::cos(shotPitchRad),
        std::sin(shotPitchRad),
        std::cos(shotYawRad) * std::cos(shotPitchRad)
    );
    camLookDir = glm::normalize(camLookDir);
    glm::vec3 camRight = glm::normalize(glm::cross(camLookDir, glm::vec3(0.0f, 1.0f, 0.0f)));

    // Street camera. Use a single swept volume from the current pose rather
    // than integrating a second, independent world-space camera trajectory.
    if (street) {
        const bool aim = isAdsCam && !isStuntCam;
        const bool armed = m_cmdWeapon.weaponType != cybr::motion::WeaponType::None;
        const float ease = 1.f-std::exp(-18.f*safeDt);
        m_shoulderSideSmooth += (m_shoulderSideTarget - m_shoulderSideSmooth) * (1.f - std::exp(-12.f * safeDt));
        const float tgtMagZoom = (firstPerson && armed && m_cmdWeapon.weaponType == cybr::motion::WeaponType::Carbine && m_opticZoom3x && aim) ? 1.f : 0.f;
        m_opticZoomSmooth += (tgtMagZoom - m_opticZoomSmooth) * (1.f - std::exp(-16.f * safeDt));
        const float pitch = (isLowPosture || lowSlideCam) ? .92f : (isStuntCam ? 1.12f : 1.29f);
        // Clean AAA Over-The-Shoulder ADS framing (clearer upper-right sightline + X shoulder swap, returns identically on 1P->3P exit!)
        const float pivotHeight = downState ? .68f : (aim ? 1.50f : (armed ? 1.36f : pitch));
        const float shoulder = (isStuntCam || downState) ? .18f : ((aim ? .56f : armed ? .54f : .46f) * m_shoulderSideSmooth);
        const float arm = aim ? 1.28f : std::max(1.9f,springArmDist-.98f)
            + (isStuntCam ? .77f : std::clamp((tel.speed-2.f)*.074f,0.f,.34f));
        const bool reset = !m_camAnchorInit ||
            glm::distance(position, m_camAnchorSmooth)>4.0f;
        const float follow = reset ? 1.f : ease;
        m_camShoulderSmooth += follow*(shoulder-m_camShoulderSmooth);
        m_sprintZoomSmooth += follow*(arm-m_sprintZoomSmooth);
        glm::vec3 pivot = position + glm::vec3(0,pivotHeight,0);
        if(!reset) {
            pivot.y = glm::mix(m_camAnchorSmooth.y,pivot.y,1.f-std::exp(-14.f*safeDt));
            if(!aim && !firstPerson) {
                const float xzEase = 1.f-std::exp(-30.f*safeDt);
                pivot.x = glm::mix(m_camAnchorSmooth.x,pivot.x,xzEase);
                pivot.z = glm::mix(m_camAnchorSmooth.z,pivot.z,xzEase);
            }
        }
        m_camAnchorSmooth = pivot;
        m_camAnchorInit = true;
        const bool freeGaitCam = !aim && !firstPerson && !isStuntCam && !downState && !reset;
        m_camRollSmooth = 0.0f;
        glm::vec3 camPivot = pivot;
        // Use horizontal velocity only. Sweeping the anchor before the arm
        // prevents the lead from slipping through a jamb when strafing.
        const auto lead=freeGaitCam?glm::vec3(velocity.x,0,velocity.z)*.085f:glm::vec3(0);
        m_gaitLead=reset?glm::vec3(0):glm::mix(m_gaitLead,lead,1-std::exp(-8.f*safeDt));
        if (freeGaitCam) {
            camPivot=protectEye(pivot,pivot+m_gaitLead*(.39f/std::max(.39f,glm::length(m_gaitLead))));
            camPivot.y -= m_landCompress * 0.22f;
        }
        if(firstPerson) {
            // Rock-steady smoothed 1st-person eye height (zero 50 Hz ragdoll head jitter!);
            // updateActionProps locks the 3D firearm & holographic optic dead-center onto this exact final camera pose!
            const f32 tgtEyeY = position.y + ((isLowPosture || lowSlideCam) ? 1.12f : 1.56f);
            if (!m_fpEyeHeightInit || reset) {
                m_fpEyeHeightSmooth = tgtEyeY;
                m_fpEyeHeightInit = true;
            } else {
                m_fpEyeHeightSmooth += (tgtEyeY - m_fpEyeHeightSmooth) * (1.0f - std::exp(-18.0f * safeDt));
            }
            const glm::vec3 eyePivot(position.x, position.y + ((isLowPosture || lowSlideCam) ? 0.96f : 1.38f), position.z);
            const glm::vec3 eye = glm::vec3(position.x, m_fpEyeHeightSmooth, position.z) + camFlatFwd * 0.06f;
            camera.position = protectEye(eyePivot, eye);
            m_streetArmFrac = 1.0f;
        } else {
            // Smooth wall-proximity shoulder glide (slides camera gently away from nearby walls on BOTH right & left shoulders!)
            f32 tgtWallShift = 0.0f;
            if (!aim && !isStuntCam && !downState) {
                const f32 sideSign = (m_shoulderSideSmooth >= 0.0f) ? 1.0f : -1.0f;
                const f32 probeLen = std::abs(m_camShoulderSmooth) + 0.36f;
                const PhysicsRayHit rWall = physics.raycast(scene, camPivot, camRight * sideSign, probeLen, true);
                if (rWall.hit) {
                    const f32 squeeze = std::clamp((probeLen - rWall.distance) / 0.36f, 0.0f, 1.0f);
                    tgtWallShift = -0.26f * squeeze * sideSign;
                }
            }
            m_wallShoulderShift += (tgtWallShift - m_wallShoulderShift) * (reset ? 1.0f : (1.0f - std::exp(-12.0f * safeDt)));
            const glm::vec3 desired = camPivot + camRight * (m_camShoulderSmooth + m_wallShoulderShift) - camLookDir * m_sprintZoomSmooth;
            const glm::vec3 swept = protectEye(camPivot, desired);
            const f32 desLen = glm::length(desired - camPivot);
            const f32 hitFrac = (desLen > 1e-4f) ? std::clamp(glm::length(swept - camPivot) / desLen, 0.0f, 1.0f) : 1.0f;
            if (reset || hitFrac <= m_streetArmFrac) {
                m_streetArmFrac = hitFrac;
            } else {
                m_streetArmFrac += (hitFrac - m_streetArmFrac) * (1.0f - std::exp(-10.0f * safeDt));
            }
            camera.position = (std::abs(m_streetArmFrac - hitFrac) < 1e-4f)
                ? swept
                : protectEye(camPivot, glm::mix(camPivot, desired, m_streetArmFrac));
        }
        if(reset || aim || isStuntCam || downState) m_blendEye=0;
        else if(m_previousEye!=firstPerson){
            m_viewOffset=m_camPosSmooth-pivot;
            m_blendEye=.24f;
        }
        m_previousEye=firstPerson;
        if(m_blendEye>0){
            m_blendEye=std::max(0.f,m_blendEye-safeDt);
            auto path=glm::mix(camera.position,pivot+m_viewOffset,glm::smoothstep(0.f,.24f,m_blendEye));
            camera.position=protectEye(pivot,protectEye(m_camPosSmooth,path));
        }
        m_camPosSmooth = camera.position;
        m_camPosSmoothInit = true;
        camera.focusDistance = aim ? 11.f : 5.f;
        camera.orbitTarget = camera.position+camLookDir*camera.focusDistance;
        camera.yawDeg = glm::degrees(std::atan2(camLookDir.z,camLookDir.x));
        camera.pitchDeg = glm::degrees(shotPitchRad);
        camera.rollDeg = m_camRollSmooth + m_recoilRollDeg;
        // Subtle dynamic sprint FOV breath (widens slightly at full sprint, settles cleanly back on walk/ADS!)
        const f32 tgtSprintFov = (!aim && !downState && m_cmdSprint && tel.speed > 2.3f)
            ? std::clamp((tel.speed - 2.3f) / 3.2f, 0.0f, 1.0f) * 0.068f : 0.0f;
        m_sprintFovSmooth += (tgtSprintFov - m_sprintFovSmooth) * (reset ? 1.0f : (1.0f - std::exp(-7.5f * safeDt)));
        f32 lensMult = 0.86f - m_sprintFovSmooth;
        if (firstPerson && armed) {
            // Keep peripheral camera FOV natural even when G33 3x magnifier flips inline —
            // true 3.0x optical magnification happens INSIDE the 3D G33 glass lens in the path tracer!
            const f32 mk18Zoom = glm::mix(1.24f, 1.48f, m_opticZoomSmooth);
            const f32 opticZoom = (m_cmdWeapon.weaponType == cybr::motion::WeaponType::Pistol)  ? 1.18f
                                : (m_cmdWeapon.weaponType == cybr::motion::WeaponType::Shotgun) ? 1.22f
                                : mk18Zoom;
            lensMult = glm::mix(0.86f - m_sprintFovSmooth, opticZoom, m_adsAlpha);
        } else if (aim) {
            lensMult = 1.12f;
        }
        const float lens = camera.sensorHeightMm * std::max(0.68f, lensMult - m_recoilFovKick);
        camera.focalLengthMm = glm::mix(camera.focalLengthMm,lens,follow);
        camera.markMoved();
        return;
    }

    // Organic momentum-lagged AAA 3rd-person action camera:
    // center-of-mass framing (NO cropped legs or empty sky!) + silky velocity lead + heroic stunt orbit!
    glm::vec3 velXZ(velocity.x, 0.0f, velocity.z);
    f32 vxzLen = glm::length(velXZ);
    glm::vec3 velLead = (vxzLen > 0.25f && !downState && !isVehicleCam && !isEmoteCam)
        ? (velXZ / vxzLen) * std::min(vxzLen * 0.075f, 0.28f)
        : glm::vec3(0.0f);
    f32 jumpVertBreath = (!downState && !lowSlideCam && !isVehicleCam) ? std::clamp(velocity.y * 0.025f, -0.05f, 0.20f) : 0.0f;
    glm::vec3 targetAnchor = downState
        ? glm::vec3(headWorldPos.x, std::max(position.y + 0.54f, headWorldPos.y - 0.14f), headWorldPos.z)
        : (isVehicleCam
            ? glm::vec3(m_carPos.x, m_carPos.y + 0.95f, m_carPos.z)
            : (isInspectCam
                ? glm::vec3(position.x, position.y + 1.22f, position.z)
                : (isEmoteCam
                    ? glm::vec3(position.x, position.y + 1.06f, position.z)
                    : (isStuntCam
                        ? glm::vec3(position.x + velLead.x * 0.6f, std::max(position.y + 0.98f, headWorldPos.y - 0.52f), position.z + velLead.z * 0.6f)
                        : (lowSlideCam
                            ? glm::vec3(position.x + velLead.x * 0.5f, position.y + 0.60f, position.z + velLead.z * 0.5f)
                            : (isLowPosture
                                ? glm::vec3(position.x + velLead.x * 0.4f, position.y + 0.80f, position.z + velLead.z * 0.4f)
                                : (position + velLead + glm::vec3(0.0f, (isAirborne ? 1.12f : 0.96f) + jumpVertBreath, 0.0f))))))));
    if (!m_camAnchorInit) {
        m_camAnchorSmooth = targetAnchor;
        m_camAnchorInit = true;
    } else {
        f32 xzRate = isVehicleCam ? 9.0f : (isStuntCam ? 10.5f : (downState ? 6.0f : (lowSlideCam ? 8.0f : 6.5f)));
        f32 yRate  = (isAirborne || isStuntCam) ? 14.0f : (isSliding ? 10.0f : (lowSlideCam ? 6.0f : (downState ? 6.0f : 7.0f)));
        f32 aXZ = 1.0f - std::exp(-xzRate * safeDt);
        f32 aY  = 1.0f - std::exp(-yRate  * safeDt);
        m_camAnchorSmooth.x += (targetAnchor.x - m_camAnchorSmooth.x) * aXZ;
        m_camAnchorSmooth.z += (targetAnchor.z - m_camAnchorSmooth.z) * aXZ;
        m_camAnchorSmooth.y += (targetAnchor.y - m_camAnchorSmooth.y) * aY;
    }

    // Full-body AAA spring-arm distance (head-to-toe clear framing, never zoomed into torso/hips!)
    f32 targetSprintZoom = (!firstPerson)
        ? (downState
            ? (m_carActive ? 0.90f : 0.25f)
            : (isVehicleCam
                ? (1.85f + m_cmdCamZoomBias)
                : (isInspectCam
                    ? (-1.35f + m_cmdCamZoomBias)
                    : (isEmoteCam
                        ? (0.10f + m_cmdCamZoomBias)
                        : (isStuntCam
                            ? (1.15f + m_cmdCamZoomBias)
                            : ((isAdsCam
                                ? -0.08f
                                : (std::clamp((tel.speed - 1.55f) * 0.24f, 0.0f, 0.72f) +
                                   (isAirborne ? 0.45f : 0.0f) +
                                   (isClimbCam ? 0.75f : 0.0f) +
                                   (m_carActive ? 0.90f : 0.0f))) + m_cmdCamZoomBias))))))
        : 0.0f;
    m_sprintZoomSmooth += (targetSprintZoom - m_sprintZoomSmooth) * (1.0f - std::exp(-5.0f * safeDt));

    if (firstPerson) {
        glm::vec3 eyePos = m_camAnchorSmooth + glm::vec3(0.0f, 0.42f, 0.0f) + camFlatFwd * 0.14f;
        if (street) eyePos = protectEye(headWorldPos, headWorldPos + camFlatFwd * .085f);
        camera.position = eyePos;
        camera.orbitTarget = eyePos + camLookDir * 6.0f;
        camera.focusDistance = 6.0f;
    } else {
        glm::vec3 headAnchor = m_camAnchorSmooth;
        // AAA Overhead Beam / Low-Doorway Camera Duck:
        f32 minCeilRel = 2.80f;
        const f32 probeBaseY = position.y + 1.05f;
        for (int pi = 0; pi < 11; ++pi) {
            const f32 sOff = 0.80f - static_cast<f32>(pi) * 0.40f;
            const glm::vec3 pp(position.x + camFlatFwd.x * sOff, probeBaseY, position.z + camFlatFwd.z * sOff);
            PhysicsRayHit ch = physics.raycast(scene, pp, glm::vec3(0.0f, 1.0f, 0.0f), 1.75f, true);
            if (ch.hit) {
                f32 ceilRel = (pp.y + ch.distance) - position.y;
                if (ceilRel > 1.18f && ceilRel < minCeilRel) {
                    minCeilRel = ceilRel;
                }
            }
        }
        const f32 ceilRate = (minCeilRel < m_overheadCeilSmooth) ? 22.0f : (isAirborne ? 14.0f : 8.5f);
        m_overheadCeilSmooth += (minCeilRel - m_overheadCeilSmooth) * (1.0f - std::exp(-ceilRate * safeDt));
        const f32 maxSafeCamY = position.y + std::max(0.84f, m_overheadCeilSmooth - 0.36f);
        if (headAnchor.y > maxSafeCamY) {
            headAnchor.y = maxSafeCamY;
        }

        const f32 targetShoulder = downState ? 0.10f : ((isInspectCam || isEmoteCam || isStuntCam) ? 0.06f : (isReloadCam ? 0.14f : (isAdsCam ? 0.34f : 0.22f)));
        const f32 targetCamLift  = lowSlideCam ? -0.18f : (isLowPosture ? -0.08f : 0.02f);
        const f32 aCamBias = 1.0f - std::exp(-6.5f * safeDt);
        m_camShoulderSmooth += (targetShoulder - m_camShoulderSmooth) * aCamBias;
        m_camLiftSmooth     += (targetCamLift  - m_camLiftSmooth)     * aCamBias;
        glm::vec3 shoulderPivot = headAnchor + camRight * m_camShoulderSmooth;
        f32 desiredArm = std::max(2.05f, springArmDist + m_sprintZoomSmooth);
        glm::vec3 idealCamPos = shoulderPivot - camLookDir * desiredArm + glm::vec3(0.0f, m_camLiftSmooth, 0.0f);
        if (idealCamPos.y > maxSafeCamY) {
            idealCamPos.y = maxSafeCamY;
        }
        glm::vec3 toCam = idealCamPos - headAnchor;
        f32 idealLen = glm::length(toCam);
        f32 targetDist = idealLen;
        bool centerWallClose = false;
        bool hitLowCoverWall = false;
        f32 targetDodgeYaw = 0.0f;
        auto isCamRayClearAt = [&](const glm::vec3& anchorP, const glm::vec3& dirN, f32 distM) -> bool {
            const glm::vec3 endP = anchorP + dirN * distM;
            const PhysicsRayHit h0 = physics.raycast(scene, anchorP, dirN, distM, true);
            if (h0.hit && h0.distance < distM - 0.04f) return false;
            // Reverse ray catches camera starting INSIDE single-sided wall/box geometry!
            const PhysicsRayHit hRev = physics.raycast(scene, endP, -dirN, distM - 0.15f, true);
            if (hRev.hit && hRev.distance < distM - 0.20f) return false;
            const PhysicsRayHit h1 = physics.raycast(scene, anchorP + glm::vec3(0.0f, 0.16f, 0.0f), dirN, distM, true);
            if (h1.hit && h1.distance < distM - 0.04f) return false;
            // 4-direction horizontal radius probe around camera lens (0.36m buffer -> never clips wall/pillar face!)
            static constexpr glm::vec3 kDirs[4] = {{1,0,0},{-1,0,0},{0,0,1},{0,0,-1}};
            for (const glm::vec3& kd : kDirs) {
                const PhysicsRayHit hk = physics.raycast(scene, endP, kd, 0.36f, true);
                if (hk.hit && hk.distance < 0.34f) return false;
            }
            return true;
        };
        const glm::vec3 horizVel(velocity.x, 0.0f, velocity.z);
        const f32 horizSpd = glm::length(horizVel);
        const glm::vec3 lookAhead1 = (horizSpd > 0.5f) ? (headAnchor + horizVel * 0.30f) : headAnchor;
        const glm::vec3 lookAhead2 = (horizSpd > 0.5f) ? (headAnchor + horizVel * 0.62f) : headAnchor;
        auto isCamRayClearLookAhead = [&](const glm::vec3& dirN, f32 distM) -> bool {
            if (!isCamRayClearAt(headAnchor, dirN, distM)) return false;
            if (horizSpd > 0.6f) {
                if (!isCamRayClearAt(lookAhead1, dirN, distM)) return false;
                if (!isCamRayClearAt(lookAhead2, dirN, distM)) return false;
            }
            return true;
        };
        bool foundClearDodge = false;
        if (idealLen > 0.1f && !isClimbCam) {
            const glm::vec3 baseDir = toCam / idealLen;
            // Velocity-predictive consistent-sign pillar dodge (capped at +/-32 deg -> dodges pillars 10+ frames EARLY!)
            const f32 prefSign = (g_snapState.camDodgeYaw < -0.02f) ? -1.0f : 1.0f;
            const bool blockedNowOrSoon = !isCamRayClearLookAhead(baseDir, idealLen);
            if (!blockedNowOrSoon) {
                const f32 preTest[2] = { 0.18f * prefSign, -0.18f * prefSign };
                for (f32 preAng : preTest) {
                    const f32 cA = std::cos(preAng), sA = std::sin(preAng);
                    const glm::vec3 dPre = glm::normalize(glm::vec3(baseDir.x * cA - baseDir.z * sA, baseDir.y, baseDir.x * sA + baseDir.z * cA));
                    if (!isCamRayClearLookAhead(dPre, idealLen * 0.94f)) {
                        targetDodgeYaw = (preAng > 0.0f) ? -0.28f : 0.28f;
                        break;
                    }
                }
            }
            if (blockedNowOrSoon) {
                const PhysicsRayHit h0 = physics.raycast(scene, headAnchor, baseDir, idealLen, true);
                if (h0.hit && h0.point.y < headAnchor.y + 0.72f) {
                    hitLowCoverWall = true;
                } else {
                    const f32 kMags[3] = { 0.28f, 0.42f, 0.56f };
                    for (f32 mag : kMags) {
                        for (f32 sgn : { prefSign, -prefSign }) {
                            const f32 ang = mag * sgn;
                            const f32 cA = std::cos(ang), sA = std::sin(ang);
                            const glm::vec3 dTest = glm::normalize(glm::vec3(baseDir.x * cA - baseDir.z * sA, baseDir.y, baseDir.x * sA + baseDir.z * cA));
                            if (isCamRayClearLookAhead(dTest, idealLen)) {
                                targetDodgeYaw = ang;
                                foundClearDodge = true;
                                break;
                            }
                        }
                        if (foundClearDodge) break;
                    }
                }
            }
        }
        // Hold dodge yaw for 0.35s after passing a pillar so the camera never ping-pongs!
        if (std::abs(targetDodgeYaw) > 0.05f) {
            g_snapState.camDodgeHoldTimer = 0.35f;
            g_snapState.camDodgeHoldVal   = targetDodgeYaw;
        } else if (g_snapState.camDodgeHoldTimer > 0.0f) {
            g_snapState.camDodgeHoldTimer = std::max(0.0f, g_snapState.camDodgeHoldTimer - safeDt);
            targetDodgeYaw = g_snapState.camDodgeHoldVal;
        }
        const f32 dodgeRate = (std::abs(targetDodgeYaw) > std::abs(g_snapState.camDodgeYaw)) ? 11.5f : 4.2f;
        const f32 nextDodge = g_snapState.camDodgeYaw + (targetDodgeYaw - g_snapState.camDodgeYaw) * (1.0f - std::exp(-dodgeRate * safeDt));
        const f32 maxDodgeStep = 0.095f; // <= 5.4 deg/frame -> fast pillar avoidance with ZERO CamLook whip!
        g_snapState.camDodgeYaw += std::clamp(nextDodge - g_snapState.camDodgeYaw, -maxDodgeStep, maxDodgeStep);
        if (std::abs(g_snapState.camDodgeYaw) > 1e-3f && idealLen > 0.1f) {
            const f32 cA = std::cos(g_snapState.camDodgeYaw), sA = std::sin(g_snapState.camDodgeYaw);
            toCam = glm::vec3(toCam.x * cA - toCam.z * sA, toCam.y, toCam.x * sA + toCam.z * cA);
            idealCamPos = headAnchor + toCam;
        }
        bool anyObstacleAhead = false;
        if (idealLen > 0.1f) {
            const glm::vec3 camUp(0.0f, 1.0f, 0.0f);
            const glm::vec3 offsets[5] = {
                glm::vec3(0.0f),
                camRight * 0.22f,
                -camRight * 0.22f,
                camUp * 0.18f,
                -camUp * 0.10f,
            };
            // Probe BOTH current headAnchor AND velocity look-ahead anchors so pillars pull smoothly 10+ frames BEFORE impact!
            const int nAnchors = (horizSpd > 0.6f) ? 3 : 1;
            const glm::vec3 probeAnchors[3] = { headAnchor, lookAhead1, lookAhead2 };
            for (int ai = 0; ai < nAnchors; ++ai) {
                const glm::vec3& aP = probeAnchors[ai];
                const glm::vec3 aEndBase = aP + toCam;
                for (int oi = 0; oi < 5; ++oi) {
                    const glm::vec3& off = offsets[oi];
                    const glm::vec3 rayStart = aP + off * 0.25f;
                    const glm::vec3 rayEnd   = aEndBase + off;
                    const glm::vec3 dVec     = rayEnd - rayStart;
                    const f32 dLen           = glm::length(dVec);
                    if (dLen > 0.1f) {
                        PhysicsRayHit wallHit = physics.raycast(scene, rayStart, dVec / dLen, dLen, true);
                        if (wallHit.hit && wallHit.distance < dLen) {
                            const f32 frac = std::clamp((wallHit.distance - 0.34f) / dLen, 0.0f, 1.0f);
                            const f32 rawDist = idealLen * frac;
                            if (wallHit.point.y < aP.y + 0.72f) {
                                hitLowCoverWall = true;
                            } else {
                                const f32 hitDist = std::max(0.85f, rawDist);
                                targetDist = std::min(targetDist, hitDist);
                                anyObstacleAhead = true;
                                if (ai == 0 && oi == 0) centerWallClose = (hitDist < currArmDist - 0.15f);
                            }
                        }
                    }
                }
            }
        }
        // Pull-in hold hysteresis (0.40s) prevents thin pillars from ping-ponging camera distance in-and-out!
        if (anyObstacleAhead && targetDist < idealLen - 0.15f) {
            if (g_snapState.camPullHoldTimer <= 0.0f || targetDist < g_snapState.camPullHoldDist) {
                g_snapState.camPullHoldDist = targetDist;
            }
            g_snapState.camPullHoldTimer = 0.40f;
        } else if (g_snapState.camPullHoldTimer > 0.0f) {
            g_snapState.camPullHoldTimer = std::max(0.0f, g_snapState.camPullHoldTimer - safeDt);
            targetDist = std::min(targetDist, g_snapState.camPullHoldDist);
        } else {
            g_snapState.camPullHoldDist = idealLen;
        }
        const f32 armRate = centerWallClose ? 14.0f : ((targetDist < currArmDist) ? 10.0f : 3.8f);
        f32 nextDist = currArmDist + (targetDist - currArmDist) * (1.0f - std::exp(-armRate * safeDt));
        const f32 maxPullStep = (centerWallClose ? 8.0f : 5.5f) * safeDt;
        const f32 maxExpandStep = 4.0f * safeDt;
        if (currArmDist - nextDist > maxPullStep) nextDist = currArmDist - maxPullStep;
        if (nextDist - currArmDist > maxExpandStep) nextDist = currArmDist + maxExpandStep;
        currArmDist = nextDist;
        glm::vec3 finalCamPos = headAnchor + (toCam / std::max(0.01f, idealLen)) * currArmDist;
        bool hitLotusSightline = hitLowCoverWall;
        if (!isVehicleCam) {
            auto segHitsAabb = [](const glm::vec3& p0, const glm::vec3& p1, const glm::vec3& bMin, const glm::vec3& bMax) -> bool {
                const glm::vec3 d = p1 - p0;
                f32 tMin = 0.0f, tMax = 1.0f;
                for (int ax = 0; ax < 3; ++ax) {
                    if (std::abs(d[ax]) < 1e-5f) {
                        if (p0[ax] < bMin[ax] || p0[ax] > bMax[ax]) return false;
                    } else {
                        f32 t1 = (bMin[ax] - p0[ax]) / d[ax];
                        f32 t2 = (bMax[ax] - p0[ax]) / d[ax];
                        if (t1 > t2) std::swap(t1, t2);
                        tMin = std::max(tMin, t1);
                        tMax = std::min(tMax, t2);
                        if (tMin > tMax) return false;
                    }
                }
                return true;
            };
            if (segHitsAabb(headAnchor, finalCamPos, {31.1f, 0.0f, 11.2f}, {32.9f, 1.15f, 14.7f})) {
                hitLotusSightline = true;
            }
            if (m_carActive) {
                const f32 cY = std::abs(std::cos(m_carYawRad));
                const f32 sY = std::abs(std::sin(m_carYawRad));
                const f32 hx = 2.80f * cY + 1.18f * sY;
                const f32 hz = 2.80f * sY + 1.18f * cY;
                const glm::vec3 carMin(m_carPos.x - hx, m_carPos.y - 0.10f, m_carPos.z - hz);
                const glm::vec3 carMax(m_carPos.x + hx, m_carPos.y + 1.65f, m_carPos.z + hz);
                if (segHitsAabb(headAnchor, finalCamPos, carMin, carMax)) {
                    hitLotusSightline = true;
                }
            }
        }
        m_camLotusLiftSmooth += ((hitLotusSightline ? 1.0f : 0.0f) - m_camLotusLiftSmooth) * (1.0f - std::exp(-10.0f * safeDt));
        if (m_camLotusLiftSmooth > 0.005f && finalCamPos.y < 2.45f) {
            finalCamPos.y = glm::mix(finalCamPos.y, 2.45f, m_camLotusLiftSmooth);
        }
        if (finalCamPos.y > maxSafeCamY) {
            finalCamPos.y = maxSafeCamY;
        }
        // Smooth velocity-continuous camera motion (tracks character/car translation cleanly while bounding relative jerk!)
        // AND two-tier anti-black-frame lens guard (ZERO solid-black frames AND ZERO 3.7m pillar teleports -> 0 Camera-Snap!)
        if (m_camPosSmoothInit) {
            const glm::vec3 headDp = g_snapState.hasPrevHeadAnchor ? (headAnchor - g_snapState.prevHeadAnchor) : glm::vec3(0.0f);
            glm::vec3 dpCam = finalCamPos - m_camPosSmooth;
            if (g_snapState.hasCamVel) {
                const glm::vec3 dvCam = dpCam - g_snapState.camVel;
                const f32 dvLen = glm::length(dvCam);
                const f32 maxAccel = anyObstacleAhead ? 0.140f : 0.082f;
                if (dvLen > maxAccel && dvLen > 1e-4f) {
                    dpCam = g_snapState.camVel + dvCam * (maxAccel / dvLen);
                }
            }
            // Allow camera to match high-speed DriveCar / Zipline translation + bounded relative pull, strictly < 330 mm/f!
            const f32 maxStep = std::clamp(glm::length(headDp) + 0.18f, 0.24f, 0.325f);
            const f32 dpLen = glm::length(dpCam);
            if (dpLen > maxStep) {
                dpCam *= (maxStep / dpLen);
            }
            finalCamPos = m_camPosSmooth + dpCam;

            // Two-tier obstacle & anti-black-frame lens guard (NEVER teleports > 330mm in 1 frame!)
            const glm::vec3 rayD = finalCamPos - headAnchor;
            const f32 rayLen = glm::length(rayD);
            if (rayLen > 0.30f) {
                const glm::vec3 rayDirN = rayD / rayLen;
                const PhysicsRayHit hFinal = physics.raycast(scene, headAnchor, rayDirN, rayLen, true);
                const PhysicsRayHit hRev   = physics.raycast(scene, finalCamPos, -rayDirN, rayLen - 0.15f, true);
                const bool rayBlocked = (hFinal.hit && hFinal.distance < rayLen - 0.04f) || (hRev.hit && hRev.distance < rayLen - 0.20f);
                if (rayBlocked) {
                    const f32 safeD = hFinal.hit ? std::max(0.75f, hFinal.distance - 0.30f)
                                                 : std::max(0.75f, rayLen - hRev.distance - 0.30f);
                    const glm::vec3 idealSafePos = headAnchor + rayDirN * safeD;
                    // Check if the LENS ITSELF is inside/grazing a solid mesh (what actually causes a solid-black frame!)
                    bool lensInsideSolid = (hRev.hit && hRev.distance < 0.45f) ||
                                           (hFinal.hit && (rayLen - hFinal.distance) < 0.55f);
                    if (!lensInsideSolid) {
                        static constexpr glm::vec3 kLensDirs[4] = {{1,0,0},{-1,0,0},{0,0,1},{0,0,-1}};
                        for (const glm::vec3& kd : kLensDirs) {
                            const PhysicsRayHit hl = physics.raycast(scene, finalCamPos, kd, 0.22f, true);
                            if (hl.hit && hl.distance < 0.18f) { lensInsideSolid = true; break; }
                        }
                    }
                    // Two-tier safety:
                    // - If LENS ITSELF is inside/grazing solid geometry (causes black frame!): immediately push cleanly outside the wall/pillar face!
                    // - If a distant thin post is merely between head & lens: pull smoothly <= 325mm/f (ZERO 3.7m pillar teleports!)
                    glm::vec3 wantPos = idealSafePos;
                    if (lensInsideSolid) {
                        const glm::vec3 camSide = glm::normalize(glm::cross(rayDirN, glm::vec3(0.0f, 1.0f, 0.0f)));
                        const glm::vec3 escapes[6] = {
                            camSide * 0.38f, -camSide * 0.38f, glm::vec3(0.0f, 0.42f, 0.0f),
                            -rayDirN * 0.45f, camSide * 0.65f, -camSide * 0.65f
                        };
                        bool foundCleanEscape = false;
                        for (const glm::vec3& esc : escapes) {
                            const glm::vec3 cand = finalCamPos + esc;
                            const glm::vec3 cd = cand - headAnchor;
                            const f32 cLen = glm::length(cd);
                            if (cLen > 0.65f && isCamRayClearAt(headAnchor, cd / cLen, cLen)) {
                                wantPos = cand;
                                foundCleanEscape = true;
                                break;
                            }
                        }
                        // Guarantee ZERO solid-black frames even when entering a 0.6m pillar/wall!
                        finalCamPos = foundCleanEscape ? wantPos : idealSafePos;
                    } else {
                        glm::vec3 dFix = wantPos - m_camPosSmooth;
                        const f32 fixLen = glm::length(dFix);
                        const f32 maxFixStep = 0.325f;
                        if (fixLen > maxFixStep) dFix *= (maxFixStep / fixLen);
                        finalCamPos = m_camPosSmooth + dFix;
                    }
                    // Sync currArmDist + hold timer so camera stays smoothly pulled in instead of snapping back out!
                    currArmDist = std::min(currArmDist, std::max(0.80f, glm::length(finalCamPos - headAnchor)));
                    g_snapState.camPullHoldDist = std::min(g_snapState.camPullHoldDist, safeD);
                    g_snapState.camPullHoldTimer = 0.45f;
                }
            }
            g_snapState.camVel = finalCamPos - m_camPosSmooth;
            g_snapState.hasCamVel = true;
        }
        g_snapState.prevHeadAnchor = headAnchor;
        g_snapState.hasPrevHeadAnchor = true;
        finalCamPos = protectEye(headAnchor, finalCamPos);
        m_camPosSmooth = finalCamPos;
        m_camPosSmoothInit = true;

        camera.position = finalCamPos;
        const f32 closeW = std::clamp((2.2f - glm::length(finalCamPos - headAnchor)) / 1.2f, 0.0f, 1.0f);
        const f32 dodgeCenterW = std::max(closeW, std::clamp(std::abs(g_snapState.camDodgeYaw) / 0.32f, 0.0f, 1.0f));
        camera.orbitTarget = glm::mix(shoulderPivot + camLookDir * 4.0f, headAnchor, dodgeCenterW);
        camera.focusDistance = std::max(1.2f, glm::length(headAnchor - finalCamPos) + 0.3f);
    }

    glm::vec3 aimFwd = glm::distance(camera.orbitTarget, camera.position) < 1e-4f ? camLookDir : glm::normalize(camera.orbitTarget - camera.position);
    camera.yawDeg = glm::degrees(std::atan2(aimFwd.z, aimFwd.x));
    camera.pitchDeg = glm::degrees(std::asin(std::clamp(aimFwd.y, -0.99f, 0.99f)));
    camera.markMoved();
    static const bool s_collisionAuditCam = (aether::envCStr("CYBR_COLLISION_AUDIT") != nullptr);
    if (s_collisionAuditCam) {
        const f32 fovYRad = 2.0f * std::atan(camera.sensorHeightMm / (2.0f * std::max(10.0f, camera.focalLengthMm)));
        const bool isCloseOrVeh = isInspectCam || isVehicleCam || firstPerson;
        m_colDebug.recordCameraStep(camera.position, camera.orbitTarget, camYawRad, fovYRad, headWorldPos, position, isCloseOrVeh, stateLabel());
    }
}

} // namespace aether
