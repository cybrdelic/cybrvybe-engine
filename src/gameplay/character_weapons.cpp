#include "gameplay/character_internal.hpp"

namespace aether {
using namespace char_detail;

void PlayableCharacterController::updateActionProps(Scene& scene, const PhysicsWorld& physics, const PhysicalCamera* camera, f32 safeDt) {
    ensureGeometryMetrics(scene);
    const auto tel = m_ragdoll->telemetry();
    const auto tact = m_cmdTactical.tacticalAction;
    const f32  actU = std::clamp(m_cmdTactical.actionPhase01, 0.0f, 1.0f);

    // 0. Cyber Security Terminal console glow state + Melee Crate Smash physical impulse!
    scene.setConsoleActivated(m_cmdConsoleActivated);
    if (m_cmdMeleeSmashPulse) {
        m_cmdMeleeSmashPulse = false;
        const glm::vec3 kickFwd(std::sin(charYawRad), 0.0f, std::cos(charYawRad));
        for (Entity e : scene.registry().view<RigidBody>()) {
            if (!scene.registry().has<Transform>(e)) continue;
            auto& rb = scene.registry().get<RigidBody>(e);
            if (rb.isStatic || rb.isKinematic) continue;
            const glm::vec3 posE = scene.registry().get<Transform>(e).position;
            const glm::vec3 d = posE - position;
            const f32 distXZ = std::hypot(d.x, d.z);
            const float reach=glm::dot(d,kickFwd);
            if (reach>0 && reach<1.55f && std::abs(d.y-.7f)<.85f &&
                distXZ*distXZ-reach*reach<.55f*.55f) {
                glm::vec3 pushDir = (distXZ > 0.1f) ? glm::normalize(glm::vec3(d.x, 0.0f, d.z) * 0.55f + kickFwd * 0.45f) : kickFwd;
                rb.velocity += pushDir * 8.6f + glm::vec3(0.0f, 3.6f + 0.8f * posE.y, 0.0f);
                rb.angularVelocity += glm::vec3(-pushDir.z, 0.5f, pushDir.x) * 6.5f;
            }
        }
    }

    // 1. Trigger finger tracking (shot impulse, viewpunch springs & audio stepped in postPhysicsUpdate before camera!)
    const f32 tgtTrigger = (m_cmdWeapon.fire || m_muzzleFlashTimer > 0.005f) ? 1.0f : 0.0f;
    m_triggerPullSmooth += (tgtTrigger - m_triggerPullSmooth) * (1.0f - std::exp(-28.0f * safeDt));

    const glm::mat4 hideM = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -12.0f, 0.0f));
    const bool carbineHeld = (m_cmdWeapon.weaponType == cybr::motion::WeaponType::Carbine ||
                              m_cmdWeapon.weaponType == cybr::motion::WeaponType::Shotgun) &&
                             !tel.weaponDropped && !tel.isKo && !tel.isGetup;
    const bool pistolHeld  = ((m_cmdWeapon.weaponType == cybr::motion::WeaponType::Pistol) ||
                              m_cmdPistolMode == 2 || m_cmdPistolMode == 3) &&
                             !tel.weaponDropped && !tel.isKo && !tel.isGetup;
    const bool isDrawCarbine    = (tact == cybr::motion::TacticalAction::DrawCarbine);
    const bool isHolsterCarbine = (tact == cybr::motion::TacticalAction::HolsterCarbine);
    const bool isReloading      = (tact == cybr::motion::TacticalAction::ReloadWeapon);

    // 1B. Synchronized 1:1 Articulated Next-Gen Parkour Props (Pendulum Braided Cyber Rope + Overhead Zipline Trolley!)
    m_ropeSimTime += safeDt;
    glm::mat4 activeRopeM(1.0f);
    glm::mat4 activeZipM(1.0f);
    if (!scene.actionRopeProp().entries.empty()) {
        const glm::vec3 ropeAnchorW = (tact == cybr::motion::TacticalAction::RopeSwing && m_cmdTactical.hasInteractTarget)
            ? m_cmdTactical.interactTargetW : glm::vec3(39.0f, 5.45f, 20.4f);
        constexpr f32 kTh0 = -0.76f;
        constexpr f32 kTh1 = +0.78f;
        f32 ropeTheta = 0.032f * std::sin(m_ropeSimTime * 1.45f);
        if (tact == cybr::motion::TacticalAction::RopeSwing) {
            if (actU < 0.76f) {
                const f32 uS = std::clamp((actU - 0.08f) / 0.68f, 0.0f, 1.0f);
                ropeTheta = 0.5f * (kTh0 + kTh1) - 0.5f * (kTh1 - kTh0) * std::cos(glm::pi<f32>() * uS);
            } else {
                const f32 uRel = (actU - 0.76f) / 0.24f;
                ropeTheta = kTh1 * std::cos(3.6f * uRel) * std::exp(-1.8f * uRel);
            }
        }
        activeRopeM = glm::translate(glm::mat4(1.0f), ropeAnchorW)
                    * glm::rotate(glm::mat4(1.0f), ropeTheta, glm::vec3(0.0f, 0.0f, 1.0f));
        scene.setDynamicPropTransform(scene.actionRopeProp(), activeRopeM, true, true);
    }
    if (!scene.actionZiplineProp().entries.empty()) {
        const glm::vec3 zipStartW = (tact == cybr::motion::TacticalAction::ZiplineRide && m_cmdTactical.hasInteractTarget)
            ? m_cmdTactical.interactTargetW : glm::vec3(24.75f, 4.15f, 20.4f);
        f32 sZip = 0.0f;
        if (tact == cybr::motion::TacticalAction::ZiplineRide) {
            const f32 uZ = std::clamp((actU - 0.06f) / 0.82f, 0.0f, 1.0f);
            sZip = 0.35f * uZ + 0.65f * uZ * uZ;
        }
        const glm::vec3 zipPosW = zipStartW + glm::vec3(8.40f * sZip, -0.513f * sZip, 0.0f);
        activeZipM = glm::translate(glm::mat4(1.0f), zipPosW);
        scene.setDynamicPropTransform(scene.actionZiplineProp(), activeZipM, true, true);
    }

    // Track active weapon transforms & ignore masks for every-frame CollisionDebugger audit!
    bool hasAuditRifle = false, auditLongIsShotgun = false, auditRifleHasMag = true, auditRifleInHand = false, auditRifleSlung = false;
    bool auditRifleIsReloading = false;
    f32 auditRifleActU = 0.0f;
    glm::vec3 auditRifleGripLoc(0.0f);
    glm::mat4 auditRifleM(1.0f);
    glm::mat4 auditRifleMagM(1.0f);
    u32 auditRifleMask = 0u;
    bool hasAuditPistol = false, auditPistolInHand = false, auditPistolHolstered = false;
    bool auditPistolIsReloading = false;
    f32 auditPistolActU = 0.0f;
    glm::vec3 auditPistolGripLoc(0.0f);
    glm::mat4 auditPistolM(1.0f);
    u32 auditPistolMask = 0u;

    // 2. Post-Retarget 0.0 mm Hand-Grip Arm IK + Full 30-Bone Procedural Finger Curl + Live 3D Firearms + Continuous Anti-Clipping!
    if (!headlessPhysics && skeletonId < scene.skeletons().size()) {
        if (m_rHandJoint < 0 || m_lHandJoint < 0 || m_lArmJoint < 0 || m_rUpLegJoint < 0) cacheHandJointIndices(scene);
        SkeletonData& skel = scene.skeletons()[skeletonId];

        // Choose anatomically accurate 30-bone finger presets for BOTH hands (ZERO flat mannequin paddles!)
        HandFingerPreset lPreset = (tel.speed > 2.2f) ? HandFingerPreset::Athletic : HandFingerPreset::Relaxed;
        HandFingerPreset rPreset = lPreset;
        if (tel.parkourMode == "ladder" || tel.parkourMode == "mantle" ||
            tact == cybr::motion::TacticalAction::LedgeHangMantle ||
            tact == cybr::motion::TacticalAction::RopeSwing ||
            tact == cybr::motion::TacticalAction::ZiplineRide) {
            lPreset = rPreset = HandFingerPreset::TightGrasp;
        } else if (tact == cybr::motion::TacticalAction::EmoteWave) {
            rPreset = HandFingerPreset::WaveOpen;
            lPreset = HandFingerPreset::Relaxed;
        } else if (tact == cybr::motion::TacticalAction::EmoteSalute) {
            rPreset = HandFingerPreset::SaluteFlat;
            lPreset = HandFingerPreset::Relaxed;
        } else if (tact == cybr::motion::TacticalAction::EmoteDanceGroove ||
                   tact == cybr::motion::TacticalAction::EmoteTauntBringIt) {
            lPreset = rPreset = HandFingerPreset::WaveOpen;
        } else if (tact == cybr::motion::TacticalAction::EmoteVictoryCheer ||
                   tact == cybr::motion::TacticalAction::MeleeBoxingCombo ||
                   tact == cybr::motion::TacticalAction::MeleeSpinKick ||
                   tact == cybr::motion::TacticalAction::AcroBackFlip ||
                   tact == cybr::motion::TacticalAction::AcroFrontFlip ||
                   tact == cybr::motion::TacticalAction::AcroSideCartwheel) {
            lPreset = rPreset = HandFingerPreset::Athletic;
        } else if (tact == cybr::motion::TacticalAction::TerminalInteract) {
            rPreset = HandFingerPreset::PointTap;
            lPreset = HandFingerPreset::Relaxed;
        } else if (tact == cybr::motion::TacticalAction::LootPickup) {
            rPreset = (actU > 0.38f) ? HandFingerPreset::PistolGrip : HandFingerPreset::Relaxed;
            lPreset = HandFingerPreset::Relaxed;
        } else if (tact == cybr::motion::TacticalAction::InspectItem) {
            rPreset = HandFingerPreset::PistolGrip;
            lPreset = HandFingerPreset::SupportWrap;
        } else if (tact == cybr::motion::TacticalAction::MeleeStrike) {
            lPreset = rPreset = HandFingerPreset::Athletic;
        } else if (tact == cybr::motion::TacticalAction::EnterCar ||
                   tact == cybr::motion::TacticalAction::SeatedDrive ||
                   tact == cybr::motion::TacticalAction::ExitCar) {
            lPreset = rPreset = HandFingerPreset::TightGrasp;
        } else if (carbineHeld || isDrawCarbine || isHolsterCarbine) {
            rPreset = HandFingerPreset::PistolGrip;
            lPreset = isReloading ? HandFingerPreset::TightGrasp : HandFingerPreset::ForegripWrap;
        } else if (pistolHeld) {
            rPreset = HandFingerPreset::PistolGrip;
            lPreset = HandFingerPreset::SupportWrap;
        }
        applyProceduralHandFingers(skel, true,  lPreset, 0.0f);
        const f32 effTrig = (tact == cybr::motion::TacticalAction::InspectItem) ? 0.55f : m_triggerPullSmooth;
        applyProceduralHandFingers(skel, false, rPreset, effTrig);
        skel.updateWorldFromLocalPose();

        // Recover live world root transform of the skinned character
        glm::mat4 charRootM(1.0f);
        for (Entity e : scene.registry().view<SkinnedMesh>()) {
            if (scene.registry().get<SkinnedMesh>(e).skeletonId == skeletonId && scene.registry().has<Transform>(e)) {
                charRootM = scene.registry().get<Transform>(e).matrix();
                break;
            }
        }
        auto jointWorldPos = [&](i32 idx) -> glm::vec3 {
            return glm::vec3(charRootM * skel.joints[static_cast<std::size_t>(idx)].worldMatrix * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
        };
        auto palmWorld = [&](i32 hIdx, i32 mIdx, glm::vec3 fallback) -> glm::vec3 {
            if (hIdx < 0) return fallback;
            glm::vec3 hw = jointWorldPos(hIdx);
            return (mIdx >= 0) ? glm::mix(hw, jointWorldPos(mIdx), m_charAnthro.palmCenterFrac) : hw;
        };
        auto smooth01 = [](f32 a, f32 b, f32 x) -> f32 {
            f32 u = std::clamp((x - a) / std::max(b - a, 1e-4f), 0.0f, 1.0f);
            return u * u * (3.0f - 2.0f * u);
        };
        // Weighted anti-snap 2-bone arm IK + bone-axis twist blending cleanly with animated pose!
        auto blendArmAndHand = [&](i32 iArm, i32 iFore, i32 iHand, i32 iMid,
                                   const glm::vec3& tgtPalmW, const glm::vec3& poleW,
                                   const glm::vec3& fW, const glm::vec3& nW,
                                   f32 blendW = 1.0f) {
            if (!std::isfinite(tgtPalmW.x + tgtPalmW.y + tgtPalmW.z)) return;
            const f32 w = std::clamp(blendW, 0.0f, 1.0f);
            if (w <= 1e-3f || iArm < 0 || iFore < 0 || iHand < 0) return;
            const glm::quat qArm0  = skel.joints[static_cast<std::size_t>(iArm)].localRotation;
            const glm::quat qFore0 = skel.joints[static_cast<std::size_t>(iFore)].localRotation;
            const glm::quat qHand0 = skel.joints[static_cast<std::size_t>(iHand)].localRotation;
            solveTwoBoneArmIK(skel, charRootM, iArm, iFore, iHand, iMid, tgtPalmW, poleW, &fW);
            alignHandAndForearmTwist(skel, charRootM, iArm, iFore, iHand, fW, nW);
            if (w < 0.995f) {
                auto slerpShort = [w](const glm::quat& a, glm::quat b) {
                    if (glm::dot(a, b) < 0.0f) b = -b;
                    return glm::normalize(glm::slerp(a, b, w));
                };
                skel.joints[static_cast<std::size_t>(iArm)].localRotation  = slerpShort(qArm0,  skel.joints[static_cast<std::size_t>(iArm)].localRotation);
                skel.joints[static_cast<std::size_t>(iFore)].localRotation = slerpShort(qFore0, skel.joints[static_cast<std::size_t>(iFore)].localRotation);
                skel.joints[static_cast<std::size_t>(iHand)].localRotation = slerpShort(qHand0, skel.joints[static_cast<std::size_t>(iHand)].localRotation);
                skel.updateWorldFromLocalPose();
            }
        };

        const glm::vec3 upRef(0.0f, 1.0f, 0.0f);
        const glm::vec3 charFwdW(std::sin(charYawRad), 0.0f, std::cos(charYawRad));
        const glm::vec3 charRightW(-charFwdW.z, 0.0f, charFwdW.x);
        glm::vec3 activeGazeAimW = charFwdW;
        glm::vec3 rPalmW = palmWorld(m_rHandJoint, m_rMidJoint, position + glm::vec3(0.0f, 1.32f, 0.0f));
        glm::vec3 lPalmW = palmWorld(m_lHandJoint, m_lMidJoint, rPalmW + charFwdW * 0.26f);
        bool lArmLocked = false;
        bool rArmLocked = false;

        // Post-Retarget 0.0 mm Contact IK driven by LIVE PHYSICS RAYCASTS & AUTO-MEASURED ANTHROPOMETRY!
        if (tact == cybr::motion::TacticalAction::TerminalInteract) {
            const f32 wTap = smooth01(0.08f, 0.28f, actU) * (1.0f - smooth01(0.74f, 0.92f, actU));
            if (wTap > 0.04f) {
                const f32 pushIn = 0.015f * std::sin(glm::pi<f32>() * std::clamp((actU - 0.36f) / 0.28f, 0.0f, 1.0f));
                // Live raycast forward toward console screen + offset back by auto-measured indexTipFromPalm!
                const glm::vec3 fallbackHit = m_cmdTactical.hasInteractTarget
                    ? m_cmdTactical.interactTargetW : (position + charFwdW * 0.85f + glm::vec3(0.0f, 1.24f, 0.0f));
                const glm::vec3 rayOrig(position.x, fallbackHit.y, position.z);
                const auto offset=fallbackHit-rayOrig;
                const float range=glm::length(offset);
                const auto direction=range>.001f ? offset/range : charFwdW;
                const auto hit=physics.raycast(scene,rayOrig,direction,range+.015f,true);
                const glm::vec3 surfPt=hit.hit ? hit.point : fallbackHit;
                const glm::vec3 surfNrm=hit.hit ? hit.normal : -direction;
                const glm::vec3 tapPalmW = surfPt + surfNrm * std::max(0.02f, m_charAnthro.indexTipFromPalm - pushIn);
                const glm::vec3 tgtW = glm::mix(rPalmW, tapPalmW, wTap);
                const glm::vec3 poleR = glm::normalize(charRightW * 0.55f - upRef * 0.80f - charFwdW * 0.22f);
                const glm::vec3 fR = glm::normalize(-surfNrm * 0.96f - upRef * 0.28f);
                const glm::vec3 nR = glm::normalize(-upRef * 0.96f + surfNrm * 0.28f);
                applyClaviclePreReach(skel, charRootM, false, tgtW, 0.22f);
                blendArmAndHand(m_rArmJoint, m_rForeJoint, m_rHandJoint, m_rMidJoint, tgtW, poleR, fR, nR, wTap);
                rPalmW = palmWorld(m_rHandJoint, m_rMidJoint, tgtW);
                rArmLocked = (wTap > 0.5f);
            }
        } else if (tact == cybr::motion::TacticalAction::LootPickup) {
            // Live downward raycast onto crate top + smooth 0.0 mm right-hand reach & continuous lift handoff!
            const f32 wGrab = smooth01(0.08f, 0.38f, actU);
            if (wGrab > 0.04f && actU < 0.38f) {
                glm::vec3 lootBase = m_cmdTactical.hasInteractTarget
                    ? m_cmdTactical.interactTargetW : (position + charFwdW * 0.40f + glm::vec3(0.0f, 0.58f, 0.0f));
                const PhysicsRayHit hTop = physics.raycast(scene, glm::vec3(lootBase.x, lootBase.y + 0.65f, lootBase.z), -upRef, 1.25f, true);
                const f32 surfY = hTop.hit ? hTop.point.y : lootBase.y;
                const f32 halfFlatZ = m_pistolMetrics.valid ? m_pistolMetrics.overallAabb.halfExtents().z : 0.018f;
                const glm::mat4 crateM = glm::translate(glm::mat4(1.0f), glm::vec3(lootBase.x, surfY + halfFlatZ + 0.002f, lootBase.z))
                                       * glm::rotate(glm::mat4(1.0f), glm::radians(32.0f), glm::vec3(0.0f, 1.0f, 0.0f))
                                       * glm::rotate(glm::mat4(1.0f), glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f));
                const glm::vec3 crateGripW = glm::vec3(crateM * glm::vec4(m_pistolMetrics.rightPalmLocal(m_charAnthro), 1.0f));
                const glm::vec3 tgtW = glm::mix(rPalmW, crateGripW, wGrab);
                const glm::vec3 poleR = glm::normalize(charRightW * 0.62f - upRef * 0.35f - charFwdW * 0.70f);
                const glm::vec3 fR = glm::normalize(charFwdW * 0.78f - upRef * 0.62f);
                const glm::vec3 nR = glm::normalize(-upRef * 0.78f - charFwdW * 0.62f);
                applyClaviclePreReach(skel, charRootM, false, tgtW, 0.18f);
                blendArmAndHand(m_rArmJoint, m_rForeJoint, m_rHandJoint, m_rMidJoint, tgtW, poleR, fR, nR, wGrab);
                rPalmW = palmWorld(m_rHandJoint, m_rMidJoint, tgtW);
                rArmLocked = (wGrab > 0.5f);
            }
        } else if (tact == cybr::motion::TacticalAction::RopeSwing && actU < 0.76f && !scene.actionRopeProp().entries.empty()) {
            // 0.0 mm 2-Hand Stacked Pendulum Rope Grip + SDF Finger Wrap synchronized 1:1 with articulated braided cyber rope!
            const f32 wRope = smooth01(0.04f, 0.16f, actU) * (1.0f - smooth01(0.70f, 0.76f, actU));
            const glm::vec3 ropeUp  = glm::normalize(glm::vec3(activeRopeM * glm::vec4(0.0f, 1.0f, 0.0f, 0.0f)));
            const glm::vec3 lGripW  = glm::vec3(activeRopeM * glm::vec4(0.0f, -2.42f, 0.0f, 1.0f)) - charRightW * 0.008f;
            const glm::vec3 rGripW  = glm::vec3(activeRopeM * glm::vec4(0.0f, -2.54f, 0.0f, 1.0f)) + charRightW * 0.008f;
            const glm::vec3 poleL   = glm::normalize(-charRightW * 0.96f + charFwdW * 0.28f - ropeUp * 0.08f);
            const glm::vec3 poleR   = glm::normalize(+charRightW * 0.96f + charFwdW * 0.28f - ropeUp * 0.08f);
            const glm::vec3 fL      = glm::normalize(charFwdW * 0.72f + charRightW * 0.68f);
            const glm::vec3 nL      = glm::normalize(charRightW * 0.76f - charFwdW * 0.62f);
            const glm::vec3 fR      = glm::normalize(charFwdW * 0.72f - charRightW * 0.68f);
            const glm::vec3 nR      = glm::normalize(-charRightW * 0.76f - charFwdW * 0.62f);
            const glm::vec3 tgtRopeL = glm::mix(lPalmW, lGripW, wRope);
            const glm::vec3 tgtRopeR = glm::mix(rPalmW, rGripW, wRope);
            applyClaviclePreReach(skel, charRootM, true,  tgtRopeL, 0.22f);
            applyClaviclePreReach(skel, charRootM, false, tgtRopeR, 0.22f);
            blendArmAndHand(m_lArmJoint, m_lForeJoint, m_lHandJoint, m_lMidJoint, tgtRopeL, poleL, fL, nL, wRope);
            blendArmAndHand(m_rArmJoint, m_rForeJoint, m_rHandJoint, m_rMidJoint, tgtRopeR, poleR, fR, nR, wRope);
            Aabb3f ropeBox{}; ropeBox.expand({-0.016f, -0.055f, -0.016f}); ropeBox.expand({+0.016f, +0.055f, +0.016f});
            solveFingersToTargetObb(skel, charRootM, m_charAnthro, true,  glm::translate(glm::mat4(1.0f), lGripW), ropeBox, FingerGraspStyle::RimGrasp);
            solveFingersToTargetObb(skel, charRootM, m_charAnthro, false, glm::translate(glm::mat4(1.0f), rGripW), ropeBox, FingerGraspStyle::RimGrasp);
            lPalmW = palmWorld(m_lHandJoint, m_lMidJoint, lGripW);
            rPalmW = palmWorld(m_rHandJoint, m_rMidJoint, rGripW);
            if (wRope >= 0.995f) {
                m_colDebug.recordHandGripError(lPalmW, lGripW, "L_Hand vs Rope", stateLabel());
                m_colDebug.recordHandGripError(rPalmW, rGripW, "R_Hand vs Rope", stateLabel());
            }
            lArmLocked = rArmLocked = (wRope > 0.5f);
        } else if (tact == cybr::motion::TacticalAction::ZiplineRide && actU < 0.86f && !scene.actionZiplineProp().entries.empty()) {
            // 0.0 mm 2-Hand Overhead Zipline Handlebar Grip + SDF Finger Wrap synchronized 1:1 with sliding trolley prop!
            const f32 wZip = smooth01(0.04f, 0.16f, actU) * (1.0f - smooth01(0.78f, 0.86f, actU));
            if (wZip > 0.04f) {
                const glm::vec3 lBarW = glm::vec3(activeZipM * glm::vec4(0.0f, -0.014f, -0.155f, 1.0f));
                const glm::vec3 rBarW = glm::vec3(activeZipM * glm::vec4(0.0f, -0.014f, +0.155f, 1.0f));
                const glm::vec3 poleL = glm::normalize(-charRightW * 0.65f + charFwdW * 0.72f - upRef * 0.20f);
                const glm::vec3 poleR = glm::normalize(+charRightW * 0.65f + charFwdW * 0.72f - upRef * 0.20f);
                const glm::vec3 fBar  = glm::normalize(charFwdW * 0.86f + upRef * 0.50f);
                const glm::vec3 nBar  = glm::normalize(-upRef * 0.86f + charFwdW * 0.50f);
                const glm::vec3 tgtZipL = glm::mix(lPalmW, lBarW, wZip);
                const glm::vec3 tgtZipR = glm::mix(rPalmW, rBarW, wZip);
                applyClaviclePreReach(skel, charRootM, true,  tgtZipL, 0.22f);
                applyClaviclePreReach(skel, charRootM, false, tgtZipR, 0.22f);
                blendArmAndHand(m_lArmJoint, m_lForeJoint, m_lHandJoint, m_lMidJoint, tgtZipL, poleL, fBar, nBar, wZip);
                blendArmAndHand(m_rArmJoint, m_rForeJoint, m_rHandJoint, m_rMidJoint, tgtZipR, poleR, fBar, nBar, wZip);
                Aabb3f barBox{}; barBox.expand({-0.018f, -0.018f, -0.055f}); barBox.expand({+0.018f, +0.018f, +0.055f});
                solveFingersToTargetObb(skel, charRootM, m_charAnthro, true,  glm::translate(glm::mat4(1.0f), lBarW), barBox, FingerGraspStyle::RimGrasp);
                solveFingersToTargetObb(skel, charRootM, m_charAnthro, false, glm::translate(glm::mat4(1.0f), rBarW), barBox, FingerGraspStyle::RimGrasp);
                lPalmW = palmWorld(m_lHandJoint, m_lMidJoint, lBarW);
                rPalmW = palmWorld(m_rHandJoint, m_rMidJoint, rBarW);
                if (wZip >= 0.995f) {
                    m_colDebug.recordHandGripError(lPalmW, lBarW, "L_Hand vs Zipline", stateLabel());
                    m_colDebug.recordHandGripError(rPalmW, rBarW, "R_Hand vs Zipline", stateLabel());
                }
                lArmLocked = rArmLocked = (wZip > 0.5f);
            }
        } else if (tact == cybr::motion::TacticalAction::LedgeHangMantle && m_cmdTactical.hasInteractTarget && actU >= 0.08f && actU <= 0.82f) {
            // 0.0 mm 2-Hand Ledge Lip Hang, Lateral Shimmy & Muscle Pull-Up Contact IK (elbows flared laterally clear of edge!)
            const f32 wLip  = smooth01(0.08f, 0.20f, actU) * (1.0f - smooth01(0.70f, 0.82f, actU));
            const f32 wShim = smooth01(0.18f, 0.44f, actU);
            if (wLip > 0.04f) {
                const glm::vec3 lipBase = m_cmdTactical.interactTargetW
                    + charRightW * (0.36f * wShim)
                    + charFwdW * 0.025f + upRef * (m_charAnthro.palmHalfThickness + 0.026f);
                const glm::vec3 lLipW = lipBase - charRightW * 0.24f;
                const glm::vec3 rLipW = lipBase + charRightW * 0.24f;
                const glm::vec3 poleL = glm::normalize(-charRightW * 0.90f - charFwdW * 0.22f - upRef * 0.36f);
                const glm::vec3 poleR = glm::normalize(+charRightW * 0.90f - charFwdW * 0.22f - upRef * 0.36f);
                const glm::vec3 fLip  = glm::normalize(charFwdW * 0.94f - upRef * 0.34f);
                const glm::vec3 nLip  = glm::normalize(-upRef * 0.94f - charFwdW * 0.34f);
                const glm::vec3 tgtLipL = glm::mix(lPalmW, lLipW, wLip);
                const glm::vec3 tgtLipR = glm::mix(rPalmW, rLipW, wLip);
                applyClaviclePreReach(skel, charRootM, true,  tgtLipL, 0.22f);
                applyClaviclePreReach(skel, charRootM, false, tgtLipR, 0.22f);
                blendArmAndHand(m_lArmJoint, m_lForeJoint, m_lHandJoint, m_lMidJoint, tgtLipL, poleL, fLip, nLip, wLip);
                blendArmAndHand(m_rArmJoint, m_rForeJoint, m_rHandJoint, m_rMidJoint, tgtLipR, poleR, fLip, nLip, wLip);
                lPalmW = palmWorld(m_lHandJoint, m_lMidJoint, lLipW);
                rPalmW = palmWorld(m_rHandJoint, m_rMidJoint, rLipW);
                lArmLocked = rArmLocked = (wLip > 0.5f);
            }
        } else if ((tact == cybr::motion::TacticalAction::SeatedDrive ||
                   (tact == cybr::motion::TacticalAction::EnterCar && actU > 0.78f)) && m_cmdCarStageCourtyard) {
            const f32 wWheel = (tact == cybr::motion::TacticalAction::SeatedDrive) ? 1.0f : smooth01(0.78f, 0.94f, actU);
            if (wWheel > 0.04f) {
                glm::mat4 carM = glm::translate(glm::mat4(1.0f), m_carPos)
                               * glm::rotate(glm::mat4(1.0f), m_carYawRad, glm::vec3(0.0f, 1.0f, 0.0f))
                               * glm::rotate(glm::mat4(1.0f), m_carPitchRad, glm::vec3(0.0f, 0.0f, 1.0f));
                const f32 steer = std::clamp(m_cmdTactical.steerWheelRad, -0.65f, 0.65f);
                const glm::vec3 swC = m_carMetrics.steeringWheelLocal;
                const f32 rRim = m_carMetrics.steeringWheelRadius;
                const f32 angL = +0.55f + steer;
                const f32 angR = -0.55f + steer;
                const glm::vec3 lRimW = glm::vec3(carM * glm::vec4(swC.x - rRim * std::cos(angL) * 0.22f,
                                                                   swC.y + rRim * std::cos(angL) * 0.55f,
                                                                   swC.z + rRim * std::sin(angL), 1.0f));
                const glm::vec3 rRimW = glm::vec3(carM * glm::vec4(swC.x - rRim * std::cos(angR) * 0.22f,
                                                                   swC.y + rRim * std::cos(angR) * 0.55f,
                                                                   swC.z + rRim * std::sin(angR), 1.0f));
                const glm::vec3 cFwd  = glm::normalize(glm::mat3(carM) * glm::vec3(-1.0f, 0.0f, 0.0f));
                const glm::vec3 cLeft = glm::normalize(glm::mat3(carM) * glm::vec3(0.0f, 0.0f, 1.0f));
                const glm::vec3 cUp   = glm::normalize(glm::mat3(carM) * glm::vec3(0.0f, 1.0f, 0.0f));
                const glm::vec3 poleL = glm::normalize(cLeft * 0.68f - cUp * 0.66f - cFwd * 0.30f);
                const glm::vec3 poleR = glm::normalize(-cLeft * 0.68f - cUp * 0.66f - cFwd * 0.30f);
                const glm::vec3 fL = glm::normalize(cFwd * 0.72f - cLeft * 0.56f + cUp * 0.40f);
                const glm::vec3 nL = glm::normalize(-cLeft * 0.72f - cUp * 0.50f - cFwd * 0.48f);
                const glm::vec3 fR = glm::normalize(cFwd * 0.72f + cLeft * 0.56f + cUp * 0.40f);
                const glm::vec3 nR = glm::normalize(+cLeft * 0.72f - cUp * 0.50f - cFwd * 0.48f);
                blendArmAndHand(m_lArmJoint, m_lForeJoint, m_lHandJoint, m_lMidJoint, glm::mix(lPalmW, lRimW, wWheel), poleL, fL, nL, wWheel);
                blendArmAndHand(m_rArmJoint, m_rForeJoint, m_rHandJoint, m_rMidJoint, glm::mix(rPalmW, rRimW, wWheel), poleR, fR, nR, wWheel);
                // Contact-solve all 30 finger phalanges cleanly onto the 24mm steering wheel rim cross-section!
                Aabb3f rimBox{};
                rimBox.expand(glm::vec3(-0.012f, -0.055f, -0.012f));
                rimBox.expand(glm::vec3(+0.012f, +0.055f, +0.012f));
                solveFingersToTargetObb(skel, charRootM, m_charAnthro, true,  glm::translate(glm::mat4(1.0f), lRimW), rimBox, FingerGraspStyle::RimGrasp);
                solveFingersToTargetObb(skel, charRootM, m_charAnthro, false, glm::translate(glm::mat4(1.0f), rRimW), rimBox, FingerGraspStyle::RimGrasp);
                lPalmW = palmWorld(m_lHandJoint, m_lMidJoint, lRimW);
                rPalmW = palmWorld(m_rHandJoint, m_rMidJoint, rRimW);
                lArmLocked = rArmLocked = (wWheel > 0.5f);
            }
        }

        // Update 15-capsule anatomical body rig BEFORE weapon & arm continuous runtime depenetration!
        m_colDebug.rig.updateFromSkeleton(skel, charRootM, m_charAnthro);

        // Compute Back-Sling matrix from auto-measured Spine2 posterior torso+shirt depth + measured rifle half-width!
        // Positioned diagonally high over the right trapezius/shoulder so reaching for the stock/tang is 100% anatomical!
        auto computeBackSlingM = [&]() -> glm::mat4 {
            glm::vec3 spineW = (m_spine2Joint >= 0) ? jointWorldPos(m_spine2Joint) : (position + glm::vec3(0.0f, 1.24f, 0.0f));
            glm::vec3 neckW  = (m_neckJoint >= 0)   ? jointWorldPos(m_neckJoint)   : (spineW + upRef * 0.22f);
            glm::vec3 torsoUp = glm::normalize(neckW - spineW);
            glm::vec3 torsoR  = glm::normalize(glm::cross(charFwdW, torsoUp));
            glm::vec3 backN   = glm::normalize(glm::cross(torsoUp, torsoR)); // points forward (+fwd)
            glm::vec3 xAx = glm::normalize(-torsoUp * 0.84f - torsoR * 0.54f); // barrel down-left, upper stock/receiver high by right shoulder!
            glm::vec3 zAx = glm::normalize(-backN);                            // side flat against back
            glm::vec3 yAx = glm::normalize(glm::cross(zAx, xAx));
            zAx = glm::normalize(glm::cross(xAx, yAx));
            const f32 rifleHalfW = m_rifleMetrics.valid ? m_rifleMetrics.overallAabb.halfExtents().z : 0.030f;
            const f32 backOff = m_charAnthro.torsoBackDepth + rifleHalfW + 0.064f;
            glm::vec3 slingPos = spineW - backN * backOff + torsoUp * 0.07f + torsoR * 0.03f;
            glm::mat4 m(1.0f);
            m[0] = glm::vec4(xAx, 0.0f); m[1] = glm::vec4(yAx, 0.0f); m[2] = glm::vec4(zAx, 0.0f); m[3] = glm::vec4(slingPos, 1.0f);
            return m;
        };
        auto computeDropLegHolsterM = [&]() -> glm::mat4 {
            glm::mat4 holM(1.0f);
            const f32 pHalfW = m_pistolMetrics.valid ? m_pistolMetrics.gripAabb.halfExtents().z : 0.015f;
            // Exact outer thigh capsule surface (thighRadius * 0.72 matches CAP_R_THIGH -> ZERO 5.3cm floating air gap!)
            const f32 thR=std::max(.055f,m_charAnthro.thighRadius);
            const f32 holLat = thR + pHalfW + 0.016f;
            const f32 holDn  = 0.24f * m_charAnthro.thighLen;
            if (m_rUpLegJoint >= 0 && m_rLegJoint >= 0) {
                const glm::vec3 hipPos  = jointWorldPos(m_rUpLegJoint);
                const glm::vec3 kneePos = jointWorldPos(m_rLegJoint);
                glm::vec3 thighDn = kneePos - hipPos;
                const f32 tLen = glm::length(thighDn);
                thighDn = (tLen > 0.05f) ? (thighDn / tLen) : -upRef;
                glm::vec3 thighR = charRightW - thighDn * glm::dot(charRightW, thighDn);
                thighR = (glm::length(thighR) > 1e-4f) ? glm::normalize(thighR) : charRightW;
                const glm::vec3 thighFwd = glm::normalize(glm::cross(thighR, thighDn));
                const glm::vec3 xAx = thighDn;
                const glm::vec3 zAx = thighR;
                const glm::vec3 yAx = thighFwd;
                const glm::vec3 holPos = hipPos + thighDn * holDn + thighR * holLat + thighFwd * 0.015f;
                holM[0] = glm::vec4(xAx, 0.0f); holM[1] = glm::vec4(yAx, 0.0f); holM[2] = glm::vec4(zAx, 0.0f); holM[3] = glm::vec4(holPos, 1.0f);
            } else {
                glm::vec3 hipsW = (m_hipsJoint >= 0) ? jointWorldPos(m_hipsJoint) : (position + glm::vec3(0.0f, 0.92f, 0.0f));
                glm::vec3 xAx = glm::normalize(-upRef * 0.96f + charFwdW * 0.28f);
                glm::vec3 zAx = charRightW;
                glm::vec3 yAx = glm::normalize(glm::cross(zAx, xAx));
                glm::vec3 holPos = hipsW + charRightW * (m_charAnthro.hipRadius + pHalfW + 0.018f) - upRef * 0.06f + charFwdW * 0.02f;
                holM[0] = glm::vec4(xAx, 0.0f); holM[1] = glm::vec4(yAx, 0.0f); holM[2] = glm::vec4(zAx, 0.0f); holM[3] = glm::vec4(holPos, 1.0f);
            }
            const glm::vec3 holFwd = glm::normalize(glm::vec3(holM[1]));
            const glm::vec3 holUp  = glm::normalize(-glm::vec3(holM[0]));
            weapon_rig::depenetrateHolsteredPistol(scene, physics, m_colDebug, holM, m_pistolMetrics, holFwd, holUp);
            return holM;
        };

        // Compute live camera basis matching PhysicalCamera::updateBasis() bit-for-bit for 0.000 mm 1st-person optic ADS & 3rd-person reticle convergence!
        const bool street = scene.worldProfile().isOpenWorld;
        glm::vec3 camFwdW(std::sin(camYawRad), 0.0f, std::cos(camYawRad));
        glm::vec3 camRgtW(-camFwdW.z, 0.0f, camFwdW.x);
        glm::vec3 camUpW(0.0f, 1.0f, 0.0f);
        glm::vec3 camAimPointW = position + camFwdW * 40.0f + glm::vec3(0.0f, 1.45f, 0.0f);
        const bool hasCamBasis = (camera != nullptr);
        if (hasCamBasis) {
            const f32 cy = glm::radians(camera->yawDeg);
            const f32 cp = glm::radians(std::clamp(camera->pitchDeg, -89.0f, 89.0f));
            camFwdW = glm::normalize(glm::vec3(std::cos(cy) * std::cos(cp), std::sin(cp), std::sin(cy) * std::cos(cp)));
            camRgtW = glm::normalize(glm::cross(camFwdW, glm::vec3(0.0f, 1.0f, 0.0f)));
            camUpW  = glm::normalize(glm::cross(camRgtW, camFwdW));
            if (std::abs(camera->rollDeg) > 0.001f) {
                const f32 cr = glm::radians(camera->rollDeg);
                const glm::vec3 r0 = camRgtW, u0 = camUpW;
                camRgtW = glm::normalize(r0 * std::cos(cr) + u0 * std::sin(cr));
                camUpW  = glm::normalize(u0 * std::cos(cr) - r0 * std::sin(cr));
            }
            if (street && m_cmdWeapon.weaponType != cybr::motion::WeaponType::None) {
                const PhysicsRayHit aimHit = physics.raycast(scene, camera->position + camFwdW * 0.25f, camFwdW, 160.0f, true);
                const f32 aimD = aimHit.hit ? std::max(2.6f, aimHit.distance + 0.25f) : 160.0f;
                camAimPointW = camera->position + camFwdW * aimD;
            }
        }

        bool flashVisibleNow = false;
        bool activeMuzzleValid = false;
        glm::vec3 activeMuzzleTipW(0.0f);
        glm::mat4 activeMuzzleMat(1.0f);
        glm::vec3 activeMuzzleDirW(1.0f, 0.0f, 0.0f);
        glm::vec3 activeEjectW(0.0f);
        glm::vec3 activeWeaponRgtW = camRgtW;
        glm::vec3 activeWeaponUpW  = camUpW;

        auto isFiniteMat4 = [](const glm::mat4& m) -> bool {
            for (int c = 0; c < 4; ++c) {
                for (int r = 0; r < 4; ++r) {
                    if (!std::isfinite(m[c][r])) return false;
                }
            }
            return glm::length(glm::vec3(m[0])) > 0.5f;
        };
        auto safeNlerpMat3 = [](const glm::mat4& m0, const glm::mat4& m1, f32 a) -> glm::mat4 {
            const f32 u = std::clamp(a, 0.0f, 1.0f);
            glm::quat q0 = glm::normalize(glm::quat_cast(glm::mat3(m0)));
            glm::quat q1 = glm::normalize(glm::quat_cast(glm::mat3(m1)));
            if (glm::dot(q0, q1) < 0.0f) q1 = -q1;
            glm::quat q = q0 * (1.0f - u) + q1 * u;
            const f32 qn = glm::length(q);
            q = (qn > 1e-5f) ? (q / qn) : q1;
            return glm::mat4_cast(q);
        };
        scene.actionShotgunProp().animationWeight=glm::smoothstep(0.f,1.f,m_rifleBoltKick);
        const bool fpStreetViewmodel = street && firstPerson && hasCamBasis && !tel.isKo && !tel.isGetup;
        m_opticTelemetryValid = false;
        Scene::PathTracedOpticState ptOptic{};
        auto updateRifleMechanicalSubparts = [&](const glm::mat4& rifleRootM, bool vis, bool prevVis) {
            if (!scene.actionRifleBoltProp().entries.empty()) {
                const glm::mat4 boltM = rifleRootM * glm::translate(glm::mat4(1.0f), glm::vec3(-0.064f * m_rifleBoltKick, 0.0f, 0.0f));
                scene.setDynamicPropTransform(scene.actionRifleBoltProp(), vis ? boltM : hideM, vis, prevVis);
            }
            if (!scene.actionRifleG33Prop().entries.empty()) {
                const glm::vec3 g33Pin(0.038f, 0.0448f, 0.0225f);
                const glm::mat4 g33FlipM = glm::translate(glm::mat4(1.0f), g33Pin)
                                         * glm::rotate(glm::mat4(1.0f), glm::radians(98.0f * m_g33FlipSmooth), glm::vec3(1.0f, 0.0f, 0.0f))
                                         * glm::translate(glm::mat4(1.0f), -g33Pin);
                scene.setDynamicPropTransform(scene.actionRifleG33Prop(), vis ? (rifleRootM * g33FlipM) : hideM, vis, prevVis);
            }
        };
        auto updatePistolMechanicalSubparts = [&](const glm::mat4& pistolRootM, bool vis, bool prevVis, bool reloadingNow, f32 relU) {
            // Slide locks rearward (0.90) on empty magazine and slams forward crisply after fresh mag seats during reload!
            const bool slideLock = m_weaponAmmoEmpty && (!reloadingNow || relU < 0.78f);
            const f32 slideTravel = std::max(m_pistolSlideKick, slideLock ? 0.90f : 0.0f);
            if (!scene.actionPistolSlideProp().entries.empty()) {
                const glm::mat4 slideM = pistolRootM * glm::translate(glm::mat4(1.0f), glm::vec3(-0.042f * slideTravel, 0.0f, 0.0f));
                scene.setDynamicPropTransform(scene.actionPistolSlideProp(), vis ? slideM : hideM, vis, prevVis);
            }
            if (!scene.actionPistolMagProp().entries.empty()) {
                glm::mat4 pMagM = pistolRootM;
                if (reloadingNow && relU >= 0.16f && relU <= 0.74f) {
                    f32 dropOff = 0.0f;
                    if (relU < 0.44f) dropOff = smooth01(0.16f, 0.42f, relU) * 0.24f;
                    else              dropOff = (1.0f - smooth01(0.48f, 0.72f, relU)) * 0.24f;
                    // Follow real 18-deg 2011 grip angle downward out of magwell!
                    pMagM = pistolRootM * glm::translate(glm::mat4(1.0f), glm::vec3(-0.31f * dropOff, -0.95f * dropOff, 0.0f));
                }
                scene.setDynamicPropTransform(scene.actionPistolMagProp(), vis ? pMagM : hideM, vis, prevVis);
            }
            if (!scene.actionPistolTriggerProp().entries.empty()) {
                const glm::mat4 trigM = pistolRootM * glm::translate(glm::mat4(1.0f), glm::vec3(-0.0055f * m_triggerPullSmooth, 0.0f, 0.0f));
                scene.setDynamicPropTransform(scene.actionPistolTriggerProp(), vis ? trigM : hideM, vis, prevVis);
            }
            if (!scene.actionPistolHammerProp().entries.empty()) {
                const auto hamPin=m_animationPivot;
                const f32 hamDeg = -46.0f * std::max(m_pistolHammerKick, slideTravel * 0.75f);
                const glm::mat4 hamM = pistolRootM * glm::translate(glm::mat4(1.0f), hamPin)
                                     * glm::rotate(glm::mat4(1.0f), glm::radians(hamDeg), glm::vec3(0.0f, 0.0f, 1.0f))
                                     * glm::translate(glm::mat4(1.0f), -hamPin);
                scene.setDynamicPropTransform(scene.actionPistolHammerProp(), vis ? hamM : hideM, vis, prevVis);
            }
        };
        bool fpHandsTargetValid = false;
        glm::mat4 fpHandsWepM(1.0f);
        glm::mat4 fpHandsMagM(1.0f);
        const FirearmMetrics* fpHandsMetrics = nullptr;
        bool fpHandsPistol = false;
        bool fpHandsReloading = false;
        f32  fpHandsActU = 0.0f;

        // Close-wall compressed-ready barrel pullback probe (both 1P and 3P so barrels never clip through walls/hedges!)
        {
            f32 tgtWallPull = 0.0f;
            if (street && hasCamBasis && m_cmdWeapon.weaponType != cybr::motion::WeaponType::None && !isReloading) {
                const glm::vec3 probeOrig = firstPerson ? (camera->position + camFwdW * 0.12f)
                    : ((m_spine2Joint>=0?jointWorldPos(m_spine2Joint):position+glm::vec3(0,m_cmdCrouchHeld?.93f:1.38f,0))
                        + camRgtW*(.14f*m_shoulderSideSmooth));
                const f32 barrelNeed = (m_cmdWeapon.weaponType == cybr::motion::WeaponType::Pistol) ? 0.54f : 0.78f;
                const PhysicsRayHit wh = physics.raycast(scene, probeOrig, camFwdW, barrelNeed, true);
                if (wh.hit && wh.distance < barrelNeed - 0.06f) {
                    tgtWallPull = std::clamp((barrelNeed - 0.06f - wh.distance) / 0.34f, 0.0f, 1.0f);
                }
            }
            // Return the view pose to neutral on release, including after a view swap.
            if(!std::isfinite(m_wallPullback))m_wallPullback=0;
            const float response=tgtWallPull>0?16.f:29.f;
            m_wallPullback += (tgtWallPull - m_wallPullback) * (1.0f - std::exp(-response * safeDt));
            if(tgtWallPull==0 && m_wallPullback<.002f)m_wallPullback=0;
        }

        if (fpStreetViewmodel) {
            // FULL-BODY 1ST-PERSON CAMERA-LOCKED VIEWMODEL + REAL HANDS IK + TRUE COLLIMATED OPTICAL ADS!
            const bool armedNow = (m_cmdWeapon.weaponType != cybr::motion::WeaponType::None) && !tel.weaponDropped;
            const bool useShotgun = armedNow && (m_cmdWeapon.weaponType == cybr::motion::WeaponType::Shotgun) && !scene.actionShotgunProp().entries.empty();
            const bool usePistol  = armedNow && (m_cmdWeapon.weaponType == cybr::motion::WeaponType::Pistol) && !scene.actionPistolProp().entries.empty();
            const bool useRifle   = armedNow && !useShotgun && !usePistol && !scene.actionRifleProp().entries.empty();

            // Keep left-foregrip weight primed to 1.0 while in 1P so returning to 3P OTS NEVER pops the left hand off the gun!
            m_leftForegripSmooth = 1.0f;
            // Shift rendered character torso 0.09 m behind eye pivot in 1P (clamped clear of back walls so backing up never clips into geometry!)
            const glm::vec3 camFlatF = glm::normalize(glm::vec3(camFwdW.x, 0.0f, camFwdW.z) + glm::vec3(0.0f, 0.0f, 1e-6f));
            f32 fpBackShift = 0.09f;
            const auto lower=position+glm::vec3(0,.39f,0);
            const auto backWh=physics.sweepCamera(scene,lower,lower-camFlatF*fpBackShift,.25f,
                std::clamp(headWorldPos.y-position.y-.58f,.2f,1.18f));
            if(backWh.hit) fpBackShift=std::max(0.f,backWh.distance-.005f);
            charRootM[3] = glm::vec4(position - camFlatF * fpBackShift, 1.0f);
            scene.setCharacterRootTransform(skeletonId, charRootM, !m_firstPose);

            if (!useRifle && m_rifleWasVisible) {
                scene.setDynamicPropTransform(scene.actionRifleProp(), hideM, false, false);
                if (!scene.actionRifleMagProp().entries.empty()) scene.setDynamicPropTransform(scene.actionRifleMagProp(), hideM, false, false);
                updateRifleMechanicalSubparts(hideM, false, false);
                m_rifleWasVisible = false;
            }
            if (!useShotgun && m_shotgunWasVisible) {
                scene.setDynamicPropTransform(scene.actionShotgunProp(), hideM, false, false);
                m_shotgunWasVisible = false;
            }
            if (!usePistol && m_pistolWasVisible) {
                scene.setDynamicPropTransform(scene.actionPistolProp(), hideM, false, false);
                updatePistolMechanicalSubparts(hideM, false, false, false, 0.0f);
                m_pistolWasVisible = false;
            }

            if (useRifle || useShotgun || usePistol) {
                const FirearmMetrics& wm = useShotgun ? m_shotgunMetrics : (usePistol ? m_pistolMetrics : m_rifleMetrics);
                const f32 adsU=isReloading?0.f:glm::smoothstep(0.f,1.f,m_adsAlpha)*(1-glm::smoothstep(.12f,.46f,m_wallPullback));
                const f32 hipScale = 1.0f - 0.93f * adsU;
                const f32 spd01 = std::clamp(tel.speed / std::max(1.0f, walkSpeed), 0.0f, 1.55f);
                const f32 breathX = std::sin(m_ropeSimTime * 1.40f) * 0.0012f * hipScale;
                const f32 breathY = std::cos(m_ropeSimTime * 2.10f) * 0.0016f * hipScale;
                const f32 walkX   = std::cos(m_gaitPhase) * (usePistol ? 0.0068f : 0.0085f) * spd01 * hipScale;
                const f32 walkY   = -std::abs(std::sin(m_gaitPhase)) * (usePistol ? 0.0078f : 0.0095f) * spd01 * hipScale;

                const f32 swayScale   = 1.0f - 0.86f * adsU;
                const f32 swayYawRad  = -m_viewSwayX * glm::radians(usePistol ? 5.2f : 4.0f) * swayScale;
                const f32 swayPitchRad= -m_viewSwayY * glm::radians(usePistol ? 4.0f : 3.2f) * swayScale;
                const f32 swayRollRad = -m_viewSwayX * glm::radians(usePistol ? 6.5f : 4.8f) * swayScale
                                      + (usePistol ? (glm::radians(-7.5f) * hipScale + m_pistolWristRoll) : 0.0f);
                const bool sprintingHip = m_cmdSprint && tel.speed > 2.8f && !isReloading && !m_cmdWeapon.fire && adsU < 0.12f;
                m_sprintViewSmooth += ((sprintingHip ? 1.0f : 0.0f) - m_sprintViewSmooth) * (1.0f - std::exp(-12.0f * safeDt));
                const f32 sprintW = m_sprintViewSmooth * (1.0f - adsU);
                f32 relRoll = 0.0f, relPitch = 0.0f, relDrop = 0.0f;
                if (isReloading) {
                    const f32 wRel = smooth01(0.00f, 0.16f, actU) * (1.0f - smooth01(0.84f, 1.00f, actU));
                    // Tactical pistol reload cants +38 deg inward to expose magwell & brass-loaded mag insertion clearly!
                    relRoll  = glm::radians(usePistol ? +38.0f : -34.0f) * wRel;
                    relPitch = glm::radians(usePistol ? +18.0f : +13.0f) * wRel;
                    relDrop  = (usePistol ? -0.025f : -0.042f) * wRel;
                }
                const f32 sprintYaw   = glm::radians(usePistol ? +22.0f : +18.0f) * sprintW;
                const f32 sprintPitch = glm::radians(usePistol ? +16.0f : -11.0f) * sprintW + glm::radians(+24.0f) * m_wallPullback;
                const f32 sprintRoll  = glm::radians(usePistol ? -20.0f : -16.0f) * sprintW + glm::radians(-22.0f) * m_wallPullback;

                // Right-handed weapon basis (+X fwd, +Y up, +Z right): +angle around +Z (camRgtW) pitches muzzle UP!
                const glm::quat qMod = glm::angleAxis(swayYawRad + sprintYaw, camUpW)
                                     * glm::angleAxis(m_recoilFlipRad + swayPitchRad + relPitch + sprintPitch, camRgtW)
                                     * glm::angleAxis(swayRollRad + relRoll + sprintRoll, camFwdW);
                const glm::vec3 wx = glm::normalize(qMod * camFwdW);
                const glm::vec3 wy = glm::normalize(qMod * camUpW);
                const glm::vec3 wz = glm::normalize(glm::cross(wx, wy));

                const glm::vec3 retLoc = wm.opticReticleLocal();
                // ADS eyebox: puts the 3D AR-coated optical lens dead-center on camera axis at exact ergonomic eye relief!
                const f32 flipEyeKick = std::clamp(m_recoilFlipRad / glm::radians(12.0f), 0.0f, 1.0f) * 0.0035f;
                const f32 magReliefOff = (useRifle && m_g33FlipSmooth < 0.99f) ? (+0.024f * (1.0f - m_g33FlipSmooth)) : 0.0f;
                const glm::vec3 adsRetW = camera->position
                    + camFwdW * (wm.adsEyeReliefM() + magReliefOff - m_recoilKickM * 0.85f - 0.10f * m_wallPullback)
                    + camRgtW * (breathX * 0.25f)
                    + camUpW  * (breathY * 0.25f + flipEyeKick + 0.03f * m_wallPullback);
                // Ergonomic hip-fire stance (extended 2-hand competition pistol framing + sleek rifle/shotgun carry!)
                const f32 hipFwd = usePistol ? 0.355f : (useShotgun ? 0.245f : 0.260f);
                const f32 hipRgt = usePistol ? 0.112f : (useShotgun ? 0.118f : 0.122f);
                const f32 hipDn  = usePistol ? 0.122f : (useShotgun ? 0.122f : 0.128f);
                const glm::vec3 hipRetW = camera->position
                    + camFwdW * (hipFwd - m_recoilKickM - 0.11f * m_wallPullback)
                    + camRgtW * (hipRgt + walkX + breathX - m_viewSwayX * 0.011f - 0.025f * sprintW - 0.03f * m_wallPullback)
                    + camUpW  * (-hipDn + walkY + breathY + relDrop - m_viewSwayY * 0.009f - 0.022f * sprintW + 0.04f * m_wallPullback);

                const glm::vec3 retTargetW = glm::mix(hipRetW, adsRetW, adsU);
                const glm::vec3 wepOriginW = retTargetW - (wx * retLoc.x + wy * retLoc.y + wz * retLoc.z);

                glm::mat4 viewWepM(1.0f);
                viewWepM[0] = glm::vec4(wx, 0.0f);
                viewWepM[1] = glm::vec4(wy, 0.0f);
                viewWepM[2] = glm::vec4(wz, 0.0f);
                viewWepM[3] = glm::vec4(wepOriginW, 1.0f);

                // Protect 1P viewmodel near-plane margin (>= 0.045m ahead of camera eye) and clamp to dual-arm reach across +-60 deg pitch!
                if (wm.valid) {
                    const f32 backEndX = wm.hasStock && wm.stockAabb.valid ? wm.stockAabb.min.x : wm.overallAabb.min.x;
                    const glm::vec3 backPtW = glm::vec3(viewWepM * glm::vec4(backEndX, 0.0f, 0.0f, 1.0f));
                    const f32 camZMin = glm::dot(backPtW - camera->position, camFwdW);
                    if (camZMin < 0.045f) {
                        viewWepM[3] += glm::vec4(camFwdW * (0.045f - camZMin), 0.0f);
                    }
                    const glm::vec3 rSh1P = (m_rArmJoint >= 0) ? jointWorldPos(m_rArmJoint) : (camera->position - camUpW * 0.18f + camRgtW * 0.18f);
                    const glm::vec3 lSh1P = (m_lArmJoint >= 0) ? jointWorldPos(m_lArmJoint) : (camera->position - camUpW * 0.18f - camRgtW * 0.18f);
                    const glm::vec3 rG1P = wm.rightPalmLocal(m_charAnthro);
                    const glm::vec3 lG1P = usePistol ? wm.leftPistolSupportPalmLocal(m_charAnthro) : wm.leftForegripPalmLocal(m_charAnthro);
                    weapon_rig::clampWeaponToDualArmReach(viewWepM, rG1P, rSh1P, isReloading ? nullptr : &lG1P, isReloading ? nullptr : &lSh1P, m_charAnthro, 0.010f, 0.010f);
                    // Alternate the two projections for the coupled near plane and arm limits.
                    for(int k=0;k<6;++k){
                        const glm::vec3 tail(viewWepM*glm::vec4(backEndX,0,0,1));
                        const float gap=.045f-glm::dot(tail-camera->position,camFwdW);
                        if(gap<=.0001f) break;
                        viewWepM[3]+=glm::vec4(camFwdW*gap,0);
                        if(k<5) weapon_rig::clampWeaponToDualArmReach(viewWepM,rG1P,rSh1P,isReloading?nullptr:&lG1P,isReloading?nullptr:&lSh1P,m_charAnthro,.010f,.010f);
                    }
                    // Lock 1P ADS optic reticle cleanly onto camera optical axis even at steep up/down pitch!
                    if (adsU > 0.55f && !isReloading) {
                        const glm::vec3 retW = glm::vec3(viewWepM * glm::vec4(wm.opticReticleLocal(), 1.0f));
                        const glm::vec3 rel = retW - camera->position;
                        const f32 zAlong = std::max(0.08f, glm::dot(rel, camFwdW));
                        const glm::vec3 offAxis = rel - camFwdW * zAlong;
                        const f32 lockW = smooth01(0.55f, 0.92f, adsU);
                        viewWepM[3] -= glm::vec4(offAxis * lockW, 0.0f);
                    }
                }

                glm::mat4 magM = viewWepM;
                if (useRifle) {
                    scene.setDynamicPropTransform(scene.actionRifleProp(), viewWepM, true, m_rifleWasVisible);
                    updateRifleMechanicalSubparts(viewWepM, true, m_rifleWasVisible);
                    if (!scene.actionRifleMagProp().entries.empty()) {
                        if (isReloading && actU >= 0.20f && actU <= 0.74f) {
                            f32 dropOff = 0.0f;
                            if (actU < 0.44f) dropOff = smooth01(0.20f, 0.42f, actU) * 0.26f;
                            else              dropOff = (1.0f - smooth01(0.48f, 0.72f, actU)) * 0.26f;
                            magM[3] -= glm::vec4(wy * dropOff, 0.0f);
                        }
                        scene.setDynamicPropTransform(scene.actionRifleMagProp(), magM, true, m_rifleWasVisible);
                    }
                    m_rifleWasVisible = true;
                } else if (useShotgun) {
                    scene.setDynamicPropTransform(scene.actionShotgunProp(), viewWepM, true, m_shotgunWasVisible);
                    m_shotgunWasVisible = true;
                } else {
                    scene.setDynamicPropTransform(scene.actionPistolProp(), viewWepM, true, m_pistolWasVisible);
                    updatePistolMechanicalSubparts(viewWepM, true, m_pistolWasVisible, isReloading, actU);
                    if (isReloading && actU >= 0.16f && actU <= 0.74f) {
                        const f32 dropOff = (actU < 0.44f) ? smooth01(0.16f, 0.42f, actU) * 0.24f
                                                           : (1.0f - smooth01(0.48f, 0.72f, actU)) * 0.24f;
                        magM = viewWepM * glm::translate(glm::mat4(1.0f), glm::vec3(-0.31f * dropOff, -0.95f * dropOff, 0.0f));
                    }
                    m_pistolWasVisible = true;
                }

                // Publish live 3D world-space frame to the GPU path tracer (true AR glass + collimated reticle + 3x G33 lens!)
                const glm::vec3 muzTipW = glm::vec3(viewWepM * glm::vec4(wm.muzzleTipLocal(), 1.0f));
                m_opticTelemetryValid = !isReloading && (m_wallPullback < 0.30f);
                m_opticWindowCenterW  = glm::vec3(viewWepM * glm::vec4(retLoc, 1.0f));
                m_opticBoreTargetW    = muzTipW + wx * 120.0f;
                m_opticWindowRadiusM  = usePistol ? 0.0115f : (useShotgun ? 0.0155f : 0.0185f);

                const bool allowG33Mag = useRifle && adsU > 0.45f && !isReloading && (tel.parkourMode.empty());
                const f32 g33MagNow = allowG33Mag ? glm::mix(3.0f, 1.0f, m_g33FlipSmooth) : 1.0f;
                const bool sLock = m_weaponAmmoEmpty && (!isReloading || actU < 0.78f);
                const f32 sTravel = usePistol ? std::max(m_pistolSlideKick, sLock ? 0.90f : 0.0f) : 0.0f;
                glm::vec3 opticLensLocal = (useRifle && g33MagNow > 1.25f) ? glm::vec3(0.0084f, 0.0688f, 0.0f) : retLoc;
                if (usePistol) opticLensLocal.x -= 0.042f * sTravel;
                ptOptic.originWorld     = glm::vec3(viewWepM * glm::vec4(opticLensLocal, 1.0f));
                ptOptic.opticType       = usePistol ? 3.0f : (useShotgun ? 2.0f : 1.0f);
                ptOptic.fwdWorld        = wx;
                ptOptic.magnification   = g33MagNow;
                ptOptic.rightWorld      = wz;
                ptOptic.apertureRadiusM = (useRifle && g33MagNow > 1.25f) ? 0.0134f : m_opticWindowRadiusM;
                ptOptic.upWorld         = wy;
                ptOptic.glowIntensity   = isReloading ? 0.35f : 1.0f;

                // Record targets for authoritative post-inertializer 1st-person real hands/arms lock!
                fpHandsTargetValid = true;
                fpHandsWepM        = viewWepM;
                fpHandsMagM        = magM;
                fpHandsMetrics     = &wm;
                fpHandsPistol      = usePistol;
                fpHandsReloading   = isReloading;
                fpHandsActU        = actU;

                if (!isReloading) {
                    flashVisibleNow   = (m_muzzleFlashTimer > 0.001f);
                    activeMuzzleValid = true;
                    activeMuzzleMat   = viewWepM * glm::translate(glm::mat4(1.0f), wm.muzzleTipLocal());
                    activeMuzzleTipW  = muzTipW;
                    activeMuzzleDirW  = wx;
                    activeEjectW      = glm::vec3(viewWepM * glm::vec4(wm.ejectionPortLocal(), 1.0f));
                    activeWeaponRgtW  = wz;
                    activeWeaponUpW   = wy;
                }
            }
        } else {
        // 3RD-PERSON WORLD-SPACE FIREARM IK & CONVERGENCE

        if (!scene.actionRifleProp().entries.empty()) {
            const bool useShotgunProp  = carbineHeld && (m_cmdWeapon.weaponType == cybr::motion::WeaponType::Shotgun) && !scene.actionShotgunProp().entries.empty();
            const FirearmMetrics& longMetrics = useShotgunProp ? m_shotgunMetrics : m_rifleMetrics;
            const bool showRifleInHand = carbineHeld || isDrawCarbine || isHolsterCarbine;
            // Stow back-slung MK18 cleanly BEFORE ducking through vehicle doorway and keep stowed until standing clear outside!
            const bool stowedInCar     = (tact == cybr::motion::TacticalAction::SeatedDrive) ||
                                         (tact == cybr::motion::TacticalAction::EnterCar && actU > 0.10f) ||
                                         (tact == cybr::motion::TacticalAction::ExitCar  && actU < 0.88f);
            const bool showRifleSlung  = m_cmdShowBackSlingRifle && !showRifleInHand && !stowedInCar;

            if (showRifleInHand) {
                const f32 aimYawW = charYawRad + m_cmdWeapon.aimYawRelRad;
                const f32 cpAim = std::cos(m_cmdWeapon.aimPitchRad);
                const f32 spAim = std::sin(m_cmdWeapon.aimPitchRad);
                const bool isRollWithRifle = (tel.parkourMode == "roll");
                const bool isLowCoverHide  = (m_cmdTactical.coverMode == cybr::motion::CoverMode::LowHide);
                glm::vec3 rawAimFwdW = glm::normalize(glm::vec3(cpAim * std::sin(aimYawW), spAim, cpAim * std::cos(aimYawW)));
                if (street && hasCamBasis && !isReloading && !isRollWithRifle && !isLowCoverHide && !isDrawCarbine && !isHolsterCarbine) {
                    const glm::vec3 shOriginW = (m_rArmJoint >= 0) ? jointWorldPos(m_rArmJoint) : (position + glm::vec3(0.0f, 1.38f, 0.0f));
                    glm::vec3 toRet = camAimPointW - shOriginW;
                    if (glm::length(toRet) > 0.5f) {
                        toRet = glm::normalize(toRet);
                        // Clamp lateral yaw relative to character chest so fast 180-deg whips never twist the arms unnaturally
                        if (glm::dot(toRet, charFwdW) > 0.55f) rawAimFwdW = toRet;
                    }
                    // Authentic low-ready tactical dip + close-wall compressed-ready pullback!
                    const bool relaxedLowReady = (m_cmdWeapon.stance == cybr::motion::WeaponStance::LowReady) && !m_cmdWeapon.fire && (m_muzzleFlashTimer <= 0.001f);
                    const f32 pitchModRad = m_recoilFlipRad + (relaxedLowReady ? glm::radians(-9.5f) : 0.0f) + glm::radians(+26.0f) * m_wallPullback;
                    if (std::abs(pitchModRad) > 1e-4f) {
                        const glm::vec3 pitchAx = glm::normalize(glm::cross(rawAimFwdW, upRef));
                        rawAimFwdW = glm::normalize(glm::angleAxis(pitchModRad, pitchAx) * rawAimFwdW);
                    }
                }
                const glm::vec3 aimFwdW = (street || isReloading || isRollWithRifle || isLowCoverHide || isDrawCarbine || isHolsterCarbine)
                    ? rawAimFwdW : m_secondary.stepWeaponInertia(rawAimFwdW, safeDt);
                activeGazeAimW = aimFwdW;
                const f32  drawUE          = isDrawCarbine ? actU : (isHolsterCarbine ? (1.0f - actU) : 1.0f);
                const glm::vec3 rGripLoc   = longMetrics.rightPalmLocal(m_charAnthro);
                const glm::vec3 lForeLoc   = longMetrics.leftForegripPalmLocal(m_charAnthro);
                const glm::vec3 rShoulderW = (m_rArmJoint >= 0) ? jointWorldPos(m_rArmJoint) : (position + glm::vec3(0.0f, 1.38f, 0.0f));
                const glm::vec3 lShoulderW = (m_lArmJoint >= 0) ? jointWorldPos(m_lArmJoint) : (position + glm::vec3(0.0f, 1.38f, 0.0f));

                // Smoothly damped roll carry blend & left-foregrip attach weight (eliminates post-roll snaps & sling pulls!)
                m_rollRifleBlend += ((isRollWithRifle ? 1.0f : 0.0f) - m_rollRifleBlend) * (1.0f - std::exp(-(isRollWithRifle ? 18.0f : 11.0f) * safeDt));
                const bool wantLeftForegrip = !isRollWithRifle && (m_rollRifleBlend < 0.25f)
                    && !isHolsterCarbine
                    && (!isDrawCarbine || drawUE > 0.74f)
                    && (!isReloading || actU < 0.06f || actU > 0.90f);
                const f32 fgRate = wantLeftForegrip ? 8.5f : 14.0f;
                m_leftForegripSmooth += ((wantLeftForegrip ? 1.0f : 0.0f) - m_leftForegripSmooth) * (1.0f - std::exp(-fgRate * safeDt));

                glm::mat4 finalRifleM(1.0f);
                bool rightHandHoldingNow = true;
                bool keepRifleSmoothSeed = false;

                // Shared ergonomic Mode-C ready/ADS solver so DrawCarbine lands 0.0 mm on the EXACT ADS pose!
                auto computeModeCRifleM = [&]() -> glm::mat4 {
                    glm::vec3 xAxis = aimFwdW;
                    if (!isReloading && !isLowCoverHide && !isDrawCarbine && !isHolsterCarbine) {
                        glm::vec3 dGrip = lPalmW - rPalmW;
                        const f32 dLen = glm::length(dGrip);
                        if (dLen > 0.14f) {
                            const f32 spanRef = (longMetrics.hasForegrip && longMetrics.gripAabb.valid)
                                ? std::max(0.15f, longMetrics.foregripAabb.center().x - longMetrics.gripAabb.center().x) : 0.255f;
                            const glm::vec3 handLine = glm::normalize(dGrip - upRef * (0.028f * std::clamp(dLen / spanRef, 0.7f, 1.3f)));
                            const f32 alignDot = glm::dot(handLine, aimFwdW);
                            if (alignDot > 0.80f) {
                                xAxis = glm::normalize(glm::mix(aimFwdW, handLine, std::clamp((alignDot - 0.80f) / 0.16f, 0.0f, 1.0f) * 0.35f));
                            }
                        }
                    }
                    glm::mat4 rm = weapon_rig::buildBasisFromAim(xAxis, upRef, glm::vec3(0.0f));
                    if (isReloading) {
                        // Authentic collarbone-workspace cant (40 deg inboard + 14 deg muzzle-up) + physical strip/seat/bolt-slap jolts!
                        auto mj = [](f32 a, f32 b, f32 u) {
                            const f32 t = std::clamp((u - a) / std::max(b - a, 1e-4f), 0.0f, 1.0f);
                            return t * t * t * (10.0f + t * (-15.0f + 6.0f * t));
                        };
                        const f32 wWork = mj(0.00f, 0.14f, actU) * (1.0f - mj(0.86f, 1.00f, actU));
                        const f32 jStrip = std::sin(glm::pi<f32>() * std::clamp((actU - 0.22f) / 0.10f, 0.0f, 1.0f));
                        const f32 jSeat  = std::sin(glm::pi<f32>() * std::clamp((actU - 0.66f) / 0.09f, 0.0f, 1.0f));
                        const f32 jBolt  = std::sin(glm::pi<f32>() * std::clamp((actU - 0.78f) / 0.09f, 0.0f, 1.0f));
                        const f32 rollDeg  = -40.0f * wWork - 5.0f * jBolt;
                        const f32 pitchDeg = +14.0f * wWork - 4.5f * jStrip + 6.5f * jSeat;
                        const glm::quat qWork = glm::angleAxis(glm::radians(pitchDeg), glm::vec3(rm[2]))
                                              * glm::angleAxis(glm::radians(rollDeg),  glm::vec3(rm[0]));
                        const glm::vec3 tx = glm::normalize(qWork * glm::vec3(rm[0]));
                        const glm::vec3 ty = glm::normalize(qWork * glm::vec3(rm[1]));
                        rm[0] = glm::vec4(tx, 0.0f);
                        rm[1] = glm::vec4(ty, 0.0f);
                        rm[2] = glm::vec4(glm::normalize(glm::cross(tx, ty)), 0.0f);
                    }
                    const glm::vec3 rx = glm::vec3(rm[0]);
                    const glm::vec3 ry = glm::vec3(rm[1]);
                    const glm::vec3 rz = glm::vec3(rm[2]);
                    glm::vec3 gripAnchorW = rPalmW;
                    if (!isLowCoverHide && !isReloading) {
                        const glm::vec3 chestRefW = (m_spine2Joint >= 0) ? jointWorldPos(m_spine2Joint) : (position + glm::vec3(0.0f, 1.24f, 0.0f));
                        const f32 latCur = glm::dot(gripAnchorW - chestRefW, charRightW);
                        const f32 latMin = m_charAnthro.torsoBackDepth + 0.042f;
                        if (latCur < latMin) gripAnchorW += charRightW * (latMin - latCur);
                        const f32 stockMinX = longMetrics.hasStock && longMetrics.stockAabb.valid ? longMetrics.stockAabb.min.x : -0.30f;
                        const f32 buttX = glm::dot((gripAnchorW - rx * rGripLoc.x + rx * stockMinX) - rShoulderW, rx);
                        if (buttX < 0.025f) gripAnchorW += rx * (0.025f - buttX);
                    }
                    rm[3] = glm::vec4(gripAnchorW - rx * (rGripLoc.x + m_recoilKickM) - ry * rGripLoc.y - rz * rGripLoc.z, 1.0f);

                    weapon_rig::solveErgonomicCqbClearance(scene, physics, rm, longMetrics, rGripLoc, charFwdW, charRightW, upRef, isLowCoverHide);
                    const u32 rIgn = (1u << CAP_R_HAND) | (m_leftForegripSmooth > 0.35f ? (1u << CAP_L_HAND) : 0u);
                    m_colDebug.depenetrateWeaponFromBody(rm, longMetrics, useShotgunProp ? "M4" : "MK18", !useShotgunProp && !isReloading, rIgn, 0.008f);
                    weapon_rig::clampWeaponToDualArmReach(
                        rm, rGripLoc, rShoulderW,
                        wantLeftForegrip ? &lForeLoc : nullptr, wantLeftForegrip ? &lShoulderW : nullptr,
                        m_charAnthro, 0.014f, 0.014f);
                    // Re-enforce body clearance AFTER reach clamp so dual-arm reach never pulls the stock/receiver back into Chest!
                    m_colDebug.depenetrateWeaponFromBody(rm, longMetrics, useShotgunProp ? "M4" : "MK18", !useShotgunProp && !isReloading, rIgn, 0.008f);
                    if (!weapon_rig::isBarrelWorldClear(scene, physics, rm, longMetrics)) {
                        weapon_rig::solveErgonomicCqbClearance(scene, physics, rm, longMetrics, rGripLoc, charFwdW, charRightW, upRef, true);
                        m_colDebug.depenetrateWeaponFromBody(rm, longMetrics, useShotgunProp ? "M4" : "MK18", !useShotgunProp && !isReloading, rIgn, 0.008f);
                        weapon_rig::clampWeaponToDualArmReach(
                            rm, rGripLoc, rShoulderW,
                            wantLeftForegrip ? &lForeLoc : nullptr, wantLeftForegrip ? &lShoulderW : nullptr,
                            m_charAnthro, 0.014f, 0.014f);
                        m_colDebug.depenetrateWeaponFromBody(rm, longMetrics, useShotgunProp ? "M4" : "MK18", !useShotgunProp && !isReloading, rIgn, 0.008f);
                        for (int wb = 0; wb < 5 && !weapon_rig::isBarrelWorldClear(scene, physics, rm, longMetrics, 0.018f); ++wb) {
                            rm[3] -= glm::vec4(charFwdW * 0.030f, 0.0f);
                            m_colDebug.depenetrateWeaponFromBody(rm, longMetrics, useShotgunProp ? "M4" : "MK18", !useShotgunProp && !isReloading, rIgn, 0.008f);
                        }
                    }
                    return rm;
                };

                // Local grab handle near upper receiver/stock tang (sits right above right trapezius when slung!)
                const glm::vec3 slingGrabLoc = glm::vec3(-0.16f, 0.02f, rGripLoc.z);
                glm::vec3 activeRGripLoc = rGripLoc;

                if (isRollWithRifle) {
                    // MODE A — TUCKED RIGHT-SIDE ROLL CARRY: MK18 stays locked in right hand along outer right side, horizontal-safe above floor!
                    glm::vec3 rollX = glm::normalize(charFwdW * 0.56f + charRightW * 0.80f + upRef * 0.22f);
                    finalRifleM = weapon_rig::buildBasisFromAim(rollX, upRef, glm::vec3(0.0f));
                    glm::vec3 origin = rPalmW - glm::mat3(finalRifleM) * rGripLoc;
                    const f32 floorY = m_ragdoll->lastFloorY();
                    origin.y = std::clamp(origin.y, floorY + 0.16f, rShoulderW.y + 0.04f);
                    finalRifleM[3] = glm::vec4(origin, 1.0f);
                    m_colDebug.depenetrateWeaponFromBody(finalRifleM, longMetrics, useShotgunProp ? "M4" : "MK18", !useShotgunProp, (1u << CAP_R_HAND), 0.008f);
                    weapon_rig::clampWeaponToDualArmReach(finalRifleM, rGripLoc, rShoulderW, nullptr, nullptr, m_charAnthro, 0.014f, 0.014f);
                    m_colDebug.depenetrateWeaponFromBody(finalRifleM, longMetrics, useShotgunProp ? "M4" : "MK18", !useShotgunProp, (1u << CAP_R_HAND), 0.008f);
                    m_hasHolsterStartRifle = false;
                } else if (isDrawCarbine || isHolsterCarbine) {
                    // MODE B — ANATOMICAL OVER-SHOULDER DRAW/HOLSTER (ZERO shoulder whip, ZERO 1-frame gun/wrist snap!):
                    const glm::mat4 slingM = computeBackSlingM();
                    glm::mat4 adsRefM = computeModeCRifleM();
                    if (isHolsterCarbine) {
                        if (!m_hasHolsterStartRifle || !isFiniteMat4(m_holsterStartRifleM)) {
                            m_holsterStartRifleM = (m_hasRifleSmooth && isFiniteMat4(m_rifleSmoothM)) ? m_rifleSmoothM : adsRefM;
                            m_hasHolsterStartRifle = true;
                        }
                        adsRefM = m_holsterStartRifleM;
                    } else {
                        m_hasHolsterStartRifle = false;
                    }
                    // Natural over-shoulder grab target strictly clear of neck & spine (0.0 mm seam at drawUE=0.34!)
                    const glm::vec3 slingGrabW = glm::vec3(slingM * glm::vec4(slingGrabLoc, 1.0f));
                    const glm::vec3 poleGrabR = glm::normalize(charRightW * 0.72f + charFwdW * 0.56f - upRef * 0.36f);
                    const glm::vec3 fGrabR    = glm::normalize(upRef * 0.74f - charFwdW * 0.52f - charRightW * 0.42f);
                    const glm::vec3 nGrabR    = glm::normalize(-charRightW * 0.85f + charFwdW * 0.50f);

                    if (drawUE < 0.34f) {
                        finalRifleM = slingM;
                        rightHandHoldingNow = false;
                        m_rifleSmoothM = slingM;
                        m_prevRifleChestW = (m_spine2Joint >= 0) ? jointWorldPos(m_spine2Joint) : (position + glm::vec3(0.0f, 1.24f, 0.0f));
                        m_hasRifleSmooth = true;
                        keepRifleSmoothSeed = true;
                        const f32 wReach = smooth01(0.02f, 0.34f, drawUE);
                        const f32 arcH   = std::sin(glm::pi<f32>() * wReach);
                        const f32 earlyOut = std::sin(glm::half_pi<f32>() * std::clamp(drawUE / 0.10f, 0.0f, 1.0f));
                        glm::vec3 tgtReachW = glm::mix(rPalmW, slingGrabW, wReach)
                            + charRightW * (0.20f * arcH + 0.085f * earlyOut) + charFwdW * (0.08f * arcH) + upRef * (0.06f * earlyOut);
                        const glm::vec3 dR = tgtReachW - rShoulderW;
                        const f32 maxR = (m_charAnthro.upperArmLen + m_charAnthro.foreArmLen) * 0.86f;
                        if (glm::length(dR) > maxR) tgtReachW = rShoulderW + glm::normalize(dR) * maxR;
                        applyClaviclePreReach(skel, charRootM, false, tgtReachW, 0.14f);
                        blendArmAndHand(m_rArmJoint, m_rForeJoint, m_rHandJoint, m_rMidJoint, tgtReachW, poleGrabR, fGrabR, nGrabR, wReach);
                        rPalmW = palmWorld(m_rHandJoint, m_rMidJoint, tgtReachW);
                        rArmLocked = (wReach > 0.5f);
                    } else {
                        const f32 sW = smooth01(0.34f, 0.92f, drawUE);
                        finalRifleM = safeNlerpMat3(slingM, adsRefM, sW);
                        const f32 arcW = std::sin(glm::pi<f32>() * sW);
                        const glm::vec3 arcOff = charRightW * (0.28f * arcW) + upRef * (0.22f * arcW) + charFwdW * (0.16f * arcW);
                        finalRifleM[3] = glm::vec4(glm::mix(glm::vec3(slingM[3]), glm::vec3(adsRefM[3]), sW) + arcOff, 1.0f);
                        activeRGripLoc = glm::mix(slingGrabLoc, rGripLoc, smooth01(0.34f, 0.72f, drawUE));
                        m_colDebug.depenetrateWeaponFromBody(finalRifleM, longMetrics, useShotgunProp ? "M4" : "MK18", !useShotgunProp, (1u << CAP_R_HAND), 0.012f);
                        weapon_rig::clampWeaponToDualArmReach(
                            finalRifleM, activeRGripLoc, rShoulderW,
                            wantLeftForegrip ? &lForeLoc : nullptr, wantLeftForegrip ? &lShoulderW : nullptr,
                            m_charAnthro, 0.014f, 0.014f);
                        m_colDebug.depenetrateWeaponFromBody(finalRifleM, longMetrics, useShotgunProp ? "M4" : "MK18", !useShotgunProp, (1u << CAP_R_HAND), 0.012f);
                    }
                } else {
                    m_hasHolsterStartRifle = false;
                    finalRifleM = computeModeCRifleM();
                }

                // True torso-relative temporal continuity & per-frame step/rot limit on MK18 transform!
                const glm::vec3 chestRefSm = (m_spine2Joint >= 0) ? jointWorldPos(m_spine2Joint) : (position + glm::vec3(0.0f, 1.24f, 0.0f));
                if (rightHandHoldingNow && m_hasRifleSmooth && isFiniteMat4(m_rifleSmoothM) && isFiniteMat4(finalRifleM)) {
                    const f32 posRate = (isDrawCarbine || isHolsterCarbine) ? 15.0f : ((isRollWithRifle || m_rollRifleBlend > 0.05f) ? 14.0f : 22.0f);
                    const f32 rotRate = (isDrawCarbine || isHolsterCarbine) ? 13.0f : ((isRollWithRifle || m_rollRifleBlend > 0.05f) ? 12.0f : 18.0f);
                    const f32 aPos = 1.0f - std::exp(-posRate * safeDt);
                    const f32 aRot = 1.0f - std::exp(-rotRate * safeDt);
                    const f32 maxRotRad = (isDrawCarbine || isHolsterCarbine || isLowCoverHide || isRollWithRifle) ? 0.16f : 0.24f;
                    const glm::quat qPrev = glm::normalize(glm::quat_cast(glm::mat3(m_rifleSmoothM)));
                    const glm::quat qTgt  = glm::normalize(glm::quat_cast(glm::mat3(finalRifleM)));
                    glm::quat qAim = (glm::dot(qPrev, qTgt) < 0.0f) ? -qTgt : qTgt;
                    glm::quat qStep = glm::slerp(qPrev, qAim, std::clamp(aRot, 0.0f, 1.0f));
                    const f32 angStep = 2.0f * std::acos(std::clamp(std::abs(glm::dot(qPrev, qStep)), 0.0f, 1.0f));
                    if (angStep > maxRotRad && angStep > 1e-4f) {
                        qStep = glm::slerp(qPrev, qStep, maxRotRad / angStep);
                    }
                    glm::mat4 smM(glm::mat3_cast(qStep));
                    const glm::vec3 prevRel = glm::vec3(m_rifleSmoothM[3]) - m_prevRifleChestW;
                    const glm::vec3 tgtRel  = glm::vec3(finalRifleM[3])    - chestRefSm;
                    glm::vec3 nextRel = glm::mix(prevRel, tgtRel, aPos);
                    const glm::vec3 dRel = nextRel - prevRel;
                    const f32 maxStepM = (isDrawCarbine || isHolsterCarbine) ? 0.085f : (isRollWithRifle ? 0.085f : 0.105f);
                    if (glm::length(dRel) > maxStepM) {
                        nextRel = prevRel + glm::normalize(dRel) * maxStepM;
                    }
                    smM[3] = glm::vec4(chestRefSm + nextRel, 1.0f);
                    const u32 rIgnSm = (1u << CAP_R_HAND) | (m_leftForegripSmooth > 0.35f ? (1u << CAP_L_HAND) : 0u);
                    m_colDebug.depenetrateWeaponFromBody(smM, longMetrics, useShotgunProp ? "M4" : "MK18", !useShotgunProp && !isReloading, rIgnSm, (isRollWithRifle || isDrawCarbine || isHolsterCarbine) ? 0.012f : 0.008f);
                    if (!isRollWithRifle && !isDrawCarbine && !isHolsterCarbine) {
                        for (int coup = 0; coup < 2; ++coup) {
                            weapon_rig::clampWeaponToDualArmReach(
                                smM, activeRGripLoc, rShoulderW,
                                wantLeftForegrip ? &lForeLoc : nullptr, wantLeftForegrip ? &lShoulderW : nullptr,
                                m_charAnthro, 0.012f, 0.008f);
                            m_colDebug.depenetrateWeaponFromBody(smM, longMetrics, useShotgunProp ? "M4" : "MK18", !useShotgunProp && !isReloading, rIgnSm, 0.008f);
                        }
                        if (wantLeftForegrip) {
                            // Keep foregrip strictly inside left arm reach without pulling back into Chest
                            weapon_rig::clampWeaponToDualArmReach(
                                smM, activeRGripLoc, rShoulderW,
                                &lForeLoc, &lShoulderW,
                                m_charAnthro, 0.012f, 0.006f);
                        }
                        if (!weapon_rig::isBarrelWorldClear(scene, physics, smM, longMetrics, 0.016f)) {
                            for (int upStep = 0; upStep < 4 && !weapon_rig::isBarrelWorldClear(scene, physics, smM, longMetrics, 0.016f); ++upStep) {
                                smM[3] += glm::vec4(upRef * 0.025f - charFwdW * 0.018f, 0.0f);
                                m_colDebug.depenetrateWeaponFromBody(smM, longMetrics, useShotgunProp ? "M4" : "MK18", !useShotgunProp && !isReloading, rIgnSm, 0.009f);
                            }
                        }
                    }
                    // Final post-depenetration chest-relative step limiter (ZERO Weapon-Snap on rolls, low-cover, or footwork!)
                    {
                        const glm::vec3 postRel = glm::vec3(smM[3]) - chestRefSm;
                        const glm::vec3 dPost = postRel - prevRel;
                        const f32 maxPostStep = 0.115f;
                        if (glm::length(dPost) > maxPostStep) {
                            smM[3] = glm::vec4(chestRefSm + prevRel + glm::normalize(dPost) * maxPostStep, 1.0f);
                        }
                        if (!isRollWithRifle && !isDrawCarbine && !isHolsterCarbine) {
                            if (!weapon_rig::isBarrelWorldClear(scene, physics, smM, longMetrics, 0.018f)) {
                                for (int upStep = 0; upStep < 5 && !weapon_rig::isBarrelWorldClear(scene, physics, smM, longMetrics, 0.018f); ++upStep) {
                                    smM[3] += glm::vec4(upRef * 0.025f - charFwdW * 0.018f, 0.0f);
                                }
                            }
                        }
                        m_colDebug.depenetrateWeaponFromBody(smM, longMetrics, useShotgunProp ? "M4" : "MK18", !useShotgunProp && !isReloading, rIgnSm, isLowCoverHide ? 0.014f : 0.008f);
                        if (!isRollWithRifle && !isDrawCarbine && !isHolsterCarbine && wantLeftForegrip) {
                            weapon_rig::clampWeaponToDualArmReach(
                                smM, activeRGripLoc, rShoulderW,
                                &lForeLoc, &lShoulderW,
                                m_charAnthro, 0.012f, 0.006f);
                        }
                    }
                    if (isFiniteMat4(smM)) {
                        finalRifleM = smM;
                    }
                }
                if (rightHandHoldingNow) {
                    if (isFiniteMat4(finalRifleM)) {
                        m_rifleSmoothM = finalRifleM;
                        m_prevRifleChestW = chestRefSm;
                        m_hasRifleSmooth = true;
                    } else {
                        AETHER_WARN("WeaponRig", "Non-finite MK18 transform rejected");
                        m_hasRifleSmooth = false;
                    }
                } else if (!keepRifleSmoothSeed) {
                    m_hasRifleSmooth = false;
                }

                // SINGLE COUPLED ARM IK + 6-DOF WRIST + SDF FINGER PASS ON FINAL REACH-CLAMPED RIFLE TRANSFORM!
                const f32 rGripTargetW = rightHandHoldingNow ? 1.0f : 0.0f;
                m_rifleRightIkSmooth += (rGripTargetW - m_rifleRightIkSmooth) * (1.0f - std::exp(-(rightHandHoldingNow ? 18.0f : 22.0f) * safeDt));
                const glm::vec3 xAxis = glm::normalize(glm::vec3(finalRifleM[0]));
                const glm::vec3 yAxis = glm::normalize(glm::vec3(finalRifleM[1]));
                const glm::vec3 zAxis = glm::normalize(glm::vec3(finalRifleM[2]));
                const u32 rIgnMask = (rightHandHoldingNow ? (1u << CAP_R_HAND) : 0u)
                                   | (m_leftForegripSmooth > 0.35f ? (1u << CAP_L_HAND) : 0u);
                m_lowHidePoleBlend += ((isLowCoverHide ? 1.0f : 0.0f) - m_lowHidePoleBlend) * (1.0f - std::exp(-12.0f * safeDt));
                if (rightHandHoldingNow) {
                    const glm::vec3 rGripW = glm::vec3(finalRifleM * glm::vec4(activeRGripLoc, 1.0f));
                    const glm::vec3 poleStandAdsR = glm::normalize(zAxis * 0.90f - yAxis * 0.40f - xAxis * 0.14f);
                    const glm::vec3 poleLowHideR  = glm::normalize(charRightW * 0.56f - upRef * 0.78f - charFwdW * 0.26f);
                    const glm::vec3 poleAdsR = glm::normalize(glm::mix(poleStandAdsR, poleLowHideR, m_lowHidePoleBlend));
                    const glm::vec3 nAdsR    = glm::normalize(-zAxis * 0.88f + xAxis * 0.47f);
                    const glm::vec3 thAdsR   = glm::normalize( yAxis * 0.94f - xAxis * 0.34f);
                    const glm::vec3 fAdsR    = glm::normalize(glm::cross(nAdsR, thAdsR));

                    // Smoothly slerp elbow pole & palm orientation from shoulder-grab -> ADS across Draw/Holster (ZERO 150-deg wrist flip!)
                    glm::vec3 poleR = poleAdsR;
                    glm::vec3 nR    = nAdsR;
                    glm::vec3 fR    = fAdsR;
                    if (isDrawCarbine || isHolsterCarbine) {
                        const f32 wOrient = smooth01(0.34f, 0.76f, drawUE);
                        const glm::vec3 poleGrabR = glm::normalize(charRightW * 0.72f + charFwdW * 0.56f - upRef * 0.36f);
                        const glm::vec3 fGrabR    = glm::normalize(upRef * 0.74f - charFwdW * 0.52f - charRightW * 0.42f);
                        const glm::vec3 nGrabR    = glm::normalize(-charRightW * 0.85f + charFwdW * 0.50f);
                        poleR = glm::normalize(glm::mix(poleGrabR, poleAdsR, wOrient));
                        fR    = glm::normalize(glm::mix(fGrabR,    fAdsR,    wOrient));
                        nR    = glm::normalize(glm::mix(nGrabR,    nAdsR,    wOrient));
                    }
                    const f32 effRBlend = 1.0f;
                    blendArmAndHand(m_rArmJoint, m_rForeJoint, m_rHandJoint, m_rMidJoint, rGripW, poleR, fR, nR, effRBlend);
                    rPalmW = palmWorld(m_rHandJoint, m_rMidJoint, rGripW);
                    rArmLocked = true;
                    if (effRBlend >= 0.995f && (!isDrawCarbine && !isHolsterCarbine || drawUE > 0.74f)) {
                        m_colDebug.recordHandGripError(rPalmW, rGripW, "R_Hand vs MK18_Grip", stateLabel());
                    }
                    if (longMetrics.gripAabb.valid) {
                        const glm::vec3 trigW = glm::vec3(finalRifleM * glm::vec4(longMetrics.triggerAabb.center(), 1.0f));
                        solveFingersToTargetObb(skel, charRootM, m_charAnthro, false, finalRifleM,
                                                longMetrics.gripAabb, FingerGraspStyle::WrapGrip,
                                                longMetrics.triggerAabb.valid ? &trigW : nullptr, m_triggerPullSmooth);
                    }
                }
                if (m_leftForegripSmooth > 0.05f) {
                    const glm::vec3 foregripW = glm::vec3(finalRifleM * glm::vec4(lForeLoc, 1.0f));
                    const glm::vec3 tgtLW     = glm::mix(lPalmW, foregripW, m_leftForegripSmooth);
                    const glm::vec3 poleL     = glm::normalize(-zAxis * 0.88f - yAxis * 0.44f - xAxis * 0.14f);
                    const glm::vec3 fL        = glm::normalize(zAxis * 0.78f + xAxis * 0.52f - yAxis * 0.34f);
                    const glm::vec3 nL        = glm::normalize(yAxis * 0.70f + zAxis * 0.55f - xAxis * 0.45f);
                    applyClaviclePreReach(skel, charRootM, true, tgtLW, 0.30f * m_leftForegripSmooth);
                    blendArmAndHand(m_lArmJoint, m_lForeJoint, m_lHandJoint, m_lMidJoint, tgtLW, poleL, fL, nL, m_leftForegripSmooth);
                    if (m_leftForegripSmooth > 0.75f && longMetrics.foregripAabb.valid) {
                        solveFingersToTargetObb(skel, charRootM, m_charAnthro, true, finalRifleM,
                                                longMetrics.foregripAabb, FingerGraspStyle::ThumbForward);
                    }
                    lPalmW = palmWorld(m_lHandJoint, m_lMidJoint, tgtLW);
                    if (m_leftForegripSmooth >= 0.995f) {
                        m_colDebug.recordHandGripError(lPalmW, tgtLW, useShotgunProp ? "L_Hand vs M4_Forend" : "L_Hand vs MK18_Foregrip", stateLabel());
                    }
                    lArmLocked = true;
                } else if (isReloading && actU >= 0.16f && actU <= 0.88f) {
                    alignHandAndForearmTwist(skel, charRootM, m_lArmJoint, m_lForeJoint, m_lHandJoint, xAxis, zAxis);
                    lPalmW = palmWorld(m_lHandJoint, m_lMidJoint, lPalmW);
                    lArmLocked = true;
                }

                if (useShotgunProp) {
                    hasAuditRifle = true; auditLongIsShotgun = true; auditRifleHasMag = false; auditRifleM = finalRifleM; auditRifleMask = rIgnMask;
                    auditRifleInHand = rightHandHoldingNow; auditRifleSlung = !rightHandHoldingNow; auditRifleGripLoc = activeRGripLoc;
                    if (m_rifleWasVisible) {
                        scene.setDynamicPropTransform(scene.actionRifleProp(), hideM, false, false);
                        if (!scene.actionRifleMagProp().entries.empty()) scene.setDynamicPropTransform(scene.actionRifleMagProp(), hideM, false, false);
                        updateRifleMechanicalSubparts(hideM, false, false);
                        m_rifleWasVisible = false;
                    }
                } else {
                    if (m_shotgunWasVisible) {
                        scene.setDynamicPropTransform(scene.actionShotgunProp(), hideM, false, false);
                        m_shotgunWasVisible = false;
                    }
                    hasAuditRifle = true; auditLongIsShotgun = false; auditRifleHasMag = !isReloading; auditRifleM = finalRifleM; auditRifleMask = rIgnMask;
                    auditRifleInHand = rightHandHoldingNow; auditRifleSlung = !rightHandHoldingNow; auditRifleGripLoc = activeRGripLoc;
                    auditRifleIsReloading = isReloading; auditRifleActU = actU;

                    // Live Detachable 3D FDE PMAG: strip spent mag downward -> clean drop/clear -> draw fresh mag from left belt pouch -> slam seat!
                    glm::mat4 magM = finalRifleM;
                    if (!scene.actionRifleMagProp().entries.empty()) {
                        if (isReloading && actU >= 0.22f && actU <= 0.72f) {
                            const glm::vec3 lMagLoc = m_rifleMetrics.leftMagPalmLocal(m_charAnthro);
                            glm::vec3 magHandOrigin = lPalmW - xAxis * lMagLoc.x - yAxis * lMagLoc.y - zAxis * lMagLoc.z;
                            if (actU < 0.34f) {
                                const f32 uS = std::clamp((actU - 0.22f) / 0.08f, 0.0f, 1.0f);
                                magM[3] = glm::vec4(glm::mix(glm::vec3(finalRifleM[3]), magHandOrigin, uS), 1.0f);
                            } else if (actU < 0.48f) {
                                const f32 uDrop = std::clamp((actU - 0.34f) / 0.14f, 0.0f, 1.0f);
                                const glm::vec3 dropPos = magHandOrigin - upRef * (0.55f * uDrop * uDrop);
                                magM = glm::translate(glm::mat4(1.0f), dropPos)
                                     * glm::mat4(glm::mat3(finalRifleM))
                                     * glm::scale(glm::mat4(1.0f), glm::vec3(std::max(0.05f, 1.0f - uDrop)));
                            } else {
                                const f32 uAppear = std::clamp((actU - 0.48f) / 0.05f, 0.0f, 1.0f);
                                const f32 uSeat   = std::clamp((0.72f - actU) / 0.07f, 0.0f, 1.0f);
                                const glm::vec3 pFresh = glm::mix(glm::vec3(finalRifleM[3]), magHandOrigin, uSeat);
                                magM = glm::translate(glm::mat4(1.0f), pFresh)
                                     * glm::mat4(glm::mat3(finalRifleM))
                                     * glm::scale(glm::mat4(1.0f), glm::vec3(std::max(0.05f, uAppear)));
                            }
                            if (m_rifleMetrics.magAabb.valid && (actU < 0.34f || actU >= 0.48f)) {
                                solveFingersToTargetObb(skel, charRootM, m_charAnthro, true, magM,
                                                        m_rifleMetrics.magAabb, FingerGraspStyle::MagBeerCan);
                            }
                        }
                    }
                    auditRifleMagM = magM;
                }

                if (carbineHeld && !isReloading) {
                    flashVisibleNow   = (m_muzzleFlashTimer > 0.001f);
                    activeMuzzleValid = true;
                    activeMuzzleMat   = finalRifleM * glm::translate(glm::mat4(1.0f), longMetrics.muzzleTipLocal());
                    activeMuzzleTipW  = glm::vec3(activeMuzzleMat[3]);
                    activeMuzzleDirW  = glm::vec3(finalRifleM[0]);
                    activeEjectW      = glm::vec3(finalRifleM * glm::vec4(longMetrics.ejectionPortLocal(), 1.0f));
                    activeWeaponRgtW  = glm::vec3(finalRifleM[2]);
                    activeWeaponUpW   = glm::vec3(finalRifleM[1]);
                }
            } else if (showRifleSlung) {
                m_rifleRightIkSmooth = 0.0f;
                if (m_shotgunWasVisible) {
                    scene.setDynamicPropTransform(scene.actionShotgunProp(), hideM, false, false);
                    m_shotgunWasVisible = false;
                }
                glm::mat4 slingM = computeBackSlingM();
                // Auto-depenetrate back-slung rifle outside Spine/Chest/Arms/Pelvis during flips, dives & dances!
                m_colDebug.depenetrateWeaponFromBody(slingM, m_rifleMetrics, "MK18_Sling", true, 0u, 0.008f);
                // Keep m_rifleSmoothM seeded on the back sling so DrawCarbine has 0.0 mm seam on frame 0!
                m_rifleSmoothM = slingM;
                m_prevRifleChestW = m_colDebug.rig.caps[CAP_CHEST].valid
                    ? 0.5f * (m_colDebug.rig.caps[CAP_CHEST].a + m_colDebug.rig.caps[CAP_CHEST].b)
                    : ((m_spine2Joint >= 0) ? jointWorldPos(m_spine2Joint) : (position + glm::vec3(0.0f, 1.24f, 0.0f)));
                m_hasRifleSmooth = true;
                hasAuditRifle = true; auditLongIsShotgun = false; auditRifleHasMag = true; auditRifleM = slingM; auditRifleMagM = slingM; auditRifleMask = 0u;
                auditRifleInHand = false; auditRifleSlung = true;
            } else if (m_rifleWasVisible || m_shotgunWasVisible) {
                m_hasRifleSmooth = false;
                m_rifleRightIkSmooth = 0.0f;
                if (m_rifleWasVisible) {
                    scene.setDynamicPropTransform(scene.actionRifleProp(), hideM, false, false);
                    updateRifleMechanicalSubparts(hideM, false, false);
                    if (!scene.actionRifleMagProp().entries.empty()) {
                        scene.setDynamicPropTransform(scene.actionRifleMagProp(), hideM, false, false);
                    }
                    m_rifleWasVisible = false;
                }
                if (m_shotgunWasVisible) {
                    scene.setDynamicPropTransform(scene.actionShotgunProp(), hideM, false, false);
                    m_shotgunWasVisible = false;
                }
            } else {
                m_hasRifleSmooth = false;
                m_rifleRightIkSmooth = 0.0f;
            }
        }

        // 3. Real 3D CYBR-2011 Competition Pistol — 100% auto-measured surface contacts, contact-solved fingers & thigh holster!
        if (!scene.actionPistolProp().entries.empty()) {
            const u8 effPMode = (m_cmdWeapon.weaponType == cybr::motion::WeaponType::Pistol && !tel.isKo && !tel.isGetup)
                ? 2u : m_cmdPistolMode; // Hidden is explicit. Only rigs requesting a carrier use mode 4.
            auto computeCratePistolM = [&]() -> glm::mat4 {
                glm::vec3 restPos(-4.96f, 0.56f, 5.40f);
                if (tact == cybr::motion::TacticalAction::LootPickup && m_cmdTactical.hasInteractTarget) {
                    restPos = m_cmdTactical.interactTargetW;
                }
                const PhysicsRayHit hTop = physics.raycast(scene, glm::vec3(restPos.x, restPos.y + 0.65f, restPos.z), -upRef, 1.25f, true);
                const f32 surfY = hTop.hit ? hTop.point.y : 0.56f;
                const f32 halfFlatZ = m_pistolMetrics.valid ? m_pistolMetrics.overallAabb.halfExtents().z : 0.018f;
                return glm::translate(glm::mat4(1.0f), glm::vec3(restPos.x, surfY + halfFlatZ + 0.002f, restPos.z))
                     * glm::rotate(glm::mat4(1.0f), glm::radians(32.0f), glm::vec3(0.0f, 1.0f, 0.0f))
                     * glm::rotate(glm::mat4(1.0f), glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f));
            };
            if (effPMode == 1) {
                glm::mat4 crateM = computeCratePistolM();
                m_pistolSmoothM = crateM;
                m_previousChest=m_spine2Joint>=0?jointWorldPos(m_spine2Joint):position+glm::vec3(0,1.24f,0);
                m_hasPistolSmooth = true;
                m_hasHolsterStartPistol = false;
                scene.setDynamicPropTransform(scene.actionPistolProp(), crateM, true, m_pistolWasVisible);
                updatePistolMechanicalSubparts(crateM, true, m_pistolWasVisible, false, 0.0f);
                m_pistolWasVisible = true;
            } else if (effPMode == 2 || effPMode == 3) {
                const bool isLootLift = (tact == cybr::motion::TacticalAction::LootPickup);
                const bool isPistolHolsterOrDraw = (tact == cybr::motion::TacticalAction::HolsterPistol ||
                                                    tact == cybr::motion::TacticalAction::DrawPistol);
                const f32 aimYawW = charYawRad + m_cmdWeapon.aimYawRelRad;
                const f32 cpAim = std::cos(m_cmdWeapon.aimPitchRad);
                const f32 spAim = std::sin(m_cmdWeapon.aimPitchRad);
                glm::vec3 xAxis = glm::normalize(glm::vec3(cpAim * std::sin(aimYawW), spAim, cpAim * std::cos(aimYawW)));
                if (street && hasCamBasis && effPMode == 2 && !isLootLift && !isPistolHolsterOrDraw) {
                    const glm::vec3 shOriginW = (m_rArmJoint >= 0) ? jointWorldPos(m_rArmJoint) : (position + glm::vec3(0.0f, 1.38f, 0.0f));
                    glm::vec3 toRet = camAimPointW - shOriginW;
                    if (glm::length(toRet) > 0.5f) {
                        toRet = glm::normalize(toRet);
                        if (glm::dot(toRet, charFwdW) > 0.55f) xAxis = toRet;
                    }
                    const bool relaxedLow = (m_cmdWeapon.stance == cybr::motion::WeaponStance::LowReady) && !m_cmdWeapon.fire && (m_muzzleFlashTimer <= 0.001f);
                    const f32 pMod = m_recoilFlipRad + (relaxedLow ? glm::radians(-8.0f) : 0.0f) + glm::radians(+22.0f) * m_wallPullback;
                    if (std::abs(pMod) > 1e-4f) {
                        const glm::vec3 pitchAx = glm::normalize(glm::cross(xAxis, upRef));
                        xAxis = glm::normalize(glm::angleAxis(pMod, pitchAx) * xAxis);
                    }
                }
                glm::vec3 zAxis = glm::normalize(glm::cross(xAxis, upRef));
                glm::vec3 yAxis = glm::normalize(glm::cross(zAxis, xAxis));

                if (effPMode == 3) {
                    const f32 sweep = std::sin(glm::two_pi<f32>() * std::clamp((actU - 0.10f) / 0.80f, 0.0f, 1.0f));
                    glm::quat qInsp = glm::angleAxis(glm::radians(24.0f * sweep - 16.0f), upRef)
                                    * glm::angleAxis(glm::radians(24.0f * sweep), xAxis);
                    xAxis = glm::normalize(qInsp * xAxis);
                    yAxis = glm::normalize(qInsp * yAxis);
                    zAxis = glm::normalize(glm::cross(xAxis, yAxis));
                }

                // Exact 6-DOF Right Hand & Forearm Pronation Alignment on pistol grip!
                if (!isLootLift && !isPistolHolsterOrDraw) {
                    const glm::vec3 nR     = glm::normalize(-zAxis * 0.88f + xAxis * 0.47f);
                    const glm::vec3 thumbR = glm::normalize( yAxis * 0.94f - xAxis * 0.34f);
                    const glm::vec3 fR     = glm::normalize(glm::cross(nR, thumbR));
                    alignHandAndForearmTwist(skel, charRootM, m_rArmJoint, m_rForeJoint, m_rHandJoint, fR, nR);
                    rPalmW = palmWorld(m_rHandJoint, m_rMidJoint, rPalmW);
                }

                // Anchor pistol using AUTO-MEASURED right palm surface contact (gripMaxZ + char.palmHalfThickness)!
                const glm::vec3 pGripLoc = m_pistolMetrics.rightPalmLocal(m_charAnthro);
                glm::vec3 pistolOrigin = rPalmW
                    - xAxis * (pGripLoc.x + m_recoilKickM)
                    - yAxis * pGripLoc.y
                    - zAxis * pGripLoc.z;
                // Enforce minimum forward chest clearance during ADS / Inspect so Left Forearm NEVER grazes Chest on transitions!
                if (!isLootLift && !isPistolHolsterOrDraw) {
                    const glm::vec3 chestW = (m_spine2Joint >= 0) ? jointWorldPos(m_spine2Joint) : (position + glm::vec3(0.0f, 1.24f, 0.0f));
                    const f32 fwdDist = glm::dot(pistolOrigin - chestW, charFwdW);
                    const f32 minFwd  = m_charAnthro.torsoBackDepth + ((effPMode == 3) ? 0.28f : 0.25f);
                    if (fwdDist < minFwd) {
                        pistolOrigin += charFwdW * (minFwd - fwdDist);
                    }
                }
                glm::mat4 pistolM(1.0f);
                pistolM[0] = glm::vec4(xAxis, 0.0f);
                pistolM[1] = glm::vec4(yAxis, 0.0f);
                pistolM[2] = glm::vec4(zAxis, 0.0f);
                pistolM[3] = glm::vec4(pistolOrigin, 1.0f);

                const glm::vec3 pRShW = (m_rArmJoint >= 0) ? jointWorldPos(m_rArmJoint) : (position + glm::vec3(0.0f, 1.38f, 0.0f));
                const glm::vec3 pLShW = (m_lArmJoint >= 0) ? jointWorldPos(m_lArmJoint) : (position + glm::vec3(0.0f, 1.38f, 0.0f));
                const glm::vec3 lPMatLoc = (effPMode == 3)
                    ? m_pistolMetrics.leftInspectCradlePalmLocal(m_charAnthro)
                    : m_pistolMetrics.leftPistolSupportPalmLocal(m_charAnthro);
                const bool pistolTwoHand = (effPMode == 2 && !isLootLift && !isPistolHolsterOrDraw) || (effPMode == 3);
                const u32 pIgnMask = (1u << CAP_R_HAND) | (pistolTwoHand ? (1u << CAP_L_HAND) : 0u);
                const glm::vec3 lPFingW = (effPMode == 3)
                    ? glm::normalize(glm::cross(glm::normalize(yAxis * 0.88f + zAxis * 0.47f), -glm::normalize(xAxis * 0.90f - zAxis * 0.30f)))
                    : glm::normalize(glm::cross(glm::normalize(zAxis * 0.94f + yAxis * 0.24f - xAxis * 0.24f), -glm::normalize(xAxis * 0.85f + yAxis * 0.52f)));
                f32 rGripWeight = 1.0f;
                if (isLootLift) {
                    m_hasHolsterStartPistol = false;
                    // Smooth 0.0 mm lift from resting Crate pose -> upright Inspect-ready pose!
                    const glm::mat4 crateM = computeCratePistolM();
                    const glm::quat qInsp0 = glm::angleAxis(glm::radians(-16.0f), upRef);
                    const glm::vec3 xReady = glm::normalize(qInsp0 * charFwdW);
                    const glm::vec3 zReady = glm::normalize(glm::cross(xReady, upRef));
                    const glm::vec3 yReady = glm::normalize(glm::cross(zReady, xReady));
                    const glm::vec3 chestW = (m_spine2Joint >= 0) ? jointWorldPos(m_spine2Joint) : (position + glm::vec3(0.0f, 1.24f, 0.0f));
                    glm::mat4 readyM(1.0f);
                    readyM[0] = glm::vec4(xReady, 0.0f);
                    readyM[1] = glm::vec4(yReady, 0.0f);
                    readyM[2] = glm::vec4(zReady, 0.0f);
                    readyM[3] = glm::vec4(chestW + charFwdW * (m_charAnthro.torsoBackDepth + 0.28f) + charRightW * 0.10f - upRef * 0.04f, 1.0f);
                    const f32 uLift = smooth01(0.38f, 0.92f, actU);
                    pistolM = safeNlerpMat3(crateM, readyM, uLift);
                    const glm::vec3 liftArc = upRef * (0.08f * std::sin(glm::pi<f32>() * uLift)) + charRightW * (0.05f * std::sin(glm::pi<f32>() * uLift));
                    pistolM[3] = glm::vec4(glm::mix(glm::vec3(crateM[3]), glm::vec3(readyM[3]), uLift) + liftArc, 1.0f);
                    xAxis = glm::normalize(glm::vec3(pistolM[0]));
                    yAxis = glm::normalize(glm::vec3(pistolM[1]));
                    zAxis = glm::normalize(glm::vec3(pistolM[2]));
                } else if (isPistolHolsterOrDraw) {
                    if (!m_hasHolsterStartPistol || !isFiniteMat4(m_holsterStartPistolM)) {
                        m_holsterStartPistolM = (m_hasPistolSmooth && isFiniteMat4(m_pistolSmoothM)) ? m_pistolSmoothM : pistolM;
                        m_hasHolsterStartPistol = true;
                    }
                    const glm::mat4 holM = computeDropLegHolsterM();
                    const f32 hU = (tact == cybr::motion::TacticalAction::HolsterPistol)
                        ? smooth01(0.06f, 0.88f, actU) : (1.0f - smooth01(0.06f, 0.88f, actU));
                    pistolM = safeNlerpMat3(m_holsterStartPistolM, holM, hU);
                    const glm::vec3 outArc = charRightW * (0.07f * std::sin(glm::pi<f32>() * hU));
                    pistolM[3] = glm::vec4(glm::mix(glm::vec3(m_holsterStartPistolM[3]), glm::vec3(holM[3]), hU) + outArc, 1.0f);
                    if (tact == cybr::motion::TacticalAction::HolsterPistol) {
                        rGripWeight = 1.0f - smooth01(0.94f, 1.00f, actU);
                    } else {
                        rGripWeight = smooth01(0.04f, 0.24f, actU);
                    }
                    xAxis = glm::normalize(glm::vec3(pistolM[0]));
                    yAxis = glm::normalize(glm::vec3(pistolM[1]));
                    zAxis = glm::normalize(glm::vec3(pistolM[2]));
                } else {
                    m_hasHolsterStartPistol = false;
                }
                const f32 pReachMargin = isPistolHolsterOrDraw ? 0.045f : 0.014f;
                const glm::vec3 pistolShift = m_colDebug.depenetrateWeaponFromBody(
                    pistolM, m_pistolMetrics, "2011", false, pIgnMask, 0.005f);
                const bool pistolReachClamped = !isLootLift &&
                    weapon_rig::clampWeaponToDualArmReach(
                        pistolM, pGripLoc, pRShW,
                        pistolTwoHand ? &lPMatLoc : nullptr, pistolTwoHand ? &pLShW : nullptr,
                        m_charAnthro, pReachMargin, 0.014f, &lPFingW);
                const bool pistolMoved = pistolReachClamped || isLootLift || isPistolHolsterOrDraw || (glm::length(pistolShift) > 0.001f) || (glm::length(glm::vec3(pistolM[3]) - (rPalmW - xAxis * (pGripLoc.x + m_recoilKickM) - yAxis * pGripLoc.y - zAxis * pGripLoc.z)) > 0.002f);
                if (m_hasPistolSmooth && isFiniteMat4(m_pistolSmoothM) && isFiniteMat4(pistolM)) {
                    const f32 aPos = 1.0f - std::exp(-(isLootLift ? 18.0f : 22.0f) * safeDt);
                    const f32 aRot = 1.0f - std::exp(-(isLootLift ? 16.0f : 20.0f) * safeDt);
                    glm::mat4 smP = safeNlerpMat3(m_pistolSmoothM, pistolM, aRot);
                    const glm::vec3 chestRefSm=m_spine2Joint>=0?jointWorldPos(m_spine2Joint):position+glm::vec3(0,1.24f,0);
                    const auto followed=glm::vec3(m_pistolSmoothM[3])+chestRefSm-m_previousChest;
                    const auto delta=(glm::vec3(pistolM[3])-followed)*aPos;
                    const auto nextPos=followed+delta*std::min(1.f,.09f/std::max(.00001f,glm::length(delta)));
                    smP[3] = glm::vec4(nextPos, 1.0f);
                    if (!isLootLift) {
                        weapon_rig::clampWeaponToDualArmReach(
                            smP, pGripLoc, pRShW,
                            pistolTwoHand ? &lPMatLoc : nullptr, pistolTwoHand ? &pLShW : nullptr,
                            m_charAnthro, pReachMargin, 0.014f, &lPFingW);
                    }
                    if (isFiniteMat4(smP)) pistolM = smP;
                    xAxis = glm::normalize(glm::vec3(pistolM[0]));
                    yAxis = glm::normalize(glm::vec3(pistolM[1]));
                    zAxis = glm::normalize(glm::vec3(pistolM[2]));
                }
                if (isFiniteMat4(pistolM)) {
                    m_pistolSmoothM = pistolM;
                    m_previousChest=m_spine2Joint>=0?jointWorldPos(m_spine2Joint):position+glm::vec3(0,1.24f,0);
                    m_hasPistolSmooth = true;
                } else {
                    m_hasPistolSmooth = false;
                }
                if ((pistolMoved || m_hasPistolSmooth) && rGripWeight > 0.04f) {
                    const glm::vec3 newPGripW = glm::vec3(pistolM * glm::vec4(pGripLoc, 1.0f));
                    glm::vec3 poleR = glm::normalize(zAxis * 0.65f - yAxis * 0.72f - xAxis * 0.22f);
                    glm::vec3 nR    = glm::normalize(-zAxis * 0.88f + xAxis * 0.47f);
                    glm::vec3 thR   = glm::normalize( yAxis * 0.94f - xAxis * 0.34f);
                    glm::vec3 fR    = glm::normalize(glm::cross(nR, thR));
                    if (isLootLift) {
                        const f32 wOrient = smooth01(0.42f, 0.88f, actU);
                        const glm::vec3 poleLow = glm::normalize(charRightW * 0.62f - upRef * 0.35f - charFwdW * 0.70f);
                        const glm::vec3 fLow    = glm::normalize(charFwdW * 0.78f - upRef * 0.62f);
                        const glm::vec3 nLow    = glm::normalize(-upRef * 0.78f - charFwdW * 0.62f);
                        poleR = glm::normalize(glm::mix(poleLow, poleR, wOrient));
                        fR    = glm::normalize(glm::mix(fLow,    fR,    wOrient));
                        nR    = glm::normalize(glm::mix(nLow,    nR,    wOrient));
                    } else if (isPistolHolsterOrDraw) {
                        const f32 hU = (tact == cybr::motion::TacticalAction::HolsterPistol)
                            ? smooth01(0.06f, 0.88f, actU) : (1.0f - smooth01(0.06f, 0.88f, actU));
                        const glm::vec3 poleHol = glm::normalize(charRightW * 0.88f - upRef * 0.22f - charFwdW * 0.38f);
                        poleR = glm::normalize(glm::mix(poleR, poleHol, hU));
                    }
                    blendArmAndHand(m_rArmJoint, m_rForeJoint, m_rHandJoint, m_rMidJoint, newPGripW, poleR, fR, nR, rGripWeight);
                    rPalmW = palmWorld(m_rHandJoint, m_rMidJoint, newPGripW);
                }
                if (rGripWeight > 0.5f) rArmLocked = true;

                // Contact-solve all 15 right-hand finger phalanges directly onto real grip_module AABB + live flat_trigger!
                if (m_pistolMetrics.gripAabb.valid && rGripWeight > 0.4f) {
                    const glm::vec3 trigW = glm::vec3(pistolM * glm::vec4(m_pistolMetrics.triggerAabb.center(), 1.0f));
                    solveFingersToTargetObb(skel, charRootM, m_charAnthro, false, pistolM,
                                            m_pistolMetrics.gripAabb, FingerGraspStyle::WrapGrip,
                                            m_pistolMetrics.triggerAabb.valid ? &trigW : nullptr, effTrig);
                }

                if (effPMode == 2 && tact != cybr::motion::TacticalAction::LootPickup &&
                    tact != cybr::motion::TacticalAction::HolsterPistol && tact != cybr::motion::TacticalAction::DrawPistol) {
                    m_pistolIkSmooth += (1.0f - m_pistolIkSmooth) * (1.0f - std::exp(-16.0f * safeDt));
                    // Auto-measured Thumbs-Forward 2-Hand Isosceles Support Grip + contact-solved left fingers wrapping outside right fingers!
                    const glm::vec3 lSupLoc = m_pistolMetrics.leftPistolSupportPalmLocal(m_charAnthro);
                    const glm::vec3 supportW = glm::vec3(pistolM * glm::vec4(lSupLoc, 1.0f));
                    const glm::vec3 poleL = glm::normalize(-zAxis * 0.92f - yAxis * 0.36f + xAxis * 0.08f);
                    const glm::vec3 nL = glm::normalize(zAxis * 0.94f + yAxis * 0.24f - xAxis * 0.24f);
                    const glm::vec3 thumbL = glm::normalize(xAxis * 0.85f + yAxis * 0.52f);
                    const glm::vec3 fL = glm::normalize(glm::cross(nL, -thumbL));
                    blendArmAndHand(m_lArmJoint, m_lForeJoint, m_lHandJoint, m_lMidJoint, supportW, poleL, fL, nL, m_pistolIkSmooth);
                    if (m_pistolMetrics.gripAabb.valid) {
                        // Inflate grip SDF by measured right finger thickness -> left fingers stop 0.0 mm OUTSIDE right fingers!
                        solveFingersToTargetObb(skel, charRootM, m_charAnthro, true, pistolM,
                                                m_pistolMetrics.gripAabb, FingerGraspStyle::ThumbForward,
                                                nullptr, 0.0f, m_charAnthro.fingerRadius[1][2] * 1.15f);
                    }
                    lArmLocked = true;
                } else if (effPMode == 3) {
                    m_pistolIkSmooth += (1.0f - m_pistolIkSmooth) * (1.0f - std::exp(-16.0f * safeDt));
                    // Auto-measured InspectItem 2-Hand Cradle underneath measured wml_body/wml_bezel weapon light!
                    const glm::vec3 lCradleLoc = m_pistolMetrics.leftInspectCradlePalmLocal(m_charAnthro);
                    const glm::vec3 cradleW = glm::vec3(pistolM * glm::vec4(lCradleLoc, 1.0f));
                    const glm::vec3 poleL = glm::normalize(-zAxis * 0.78f - yAxis * 0.60f - xAxis * 0.16f);
                    const glm::vec3 nL = glm::normalize(yAxis * 0.88f + zAxis * 0.47f);
                    const glm::vec3 thumbL = glm::normalize(xAxis * 0.90f - zAxis * 0.30f);
                    const glm::vec3 fL = glm::normalize(glm::cross(nL, -thumbL));
                    blendArmAndHand(m_lArmJoint, m_lForeJoint, m_lHandJoint, m_lMidJoint, cradleW, poleL, fL, nL, m_pistolIkSmooth);
                    if (m_pistolMetrics.hasUnderbarrel && m_pistolMetrics.underbarrelAabb.valid) {
                        solveFingersToTargetObb(skel, charRootM, m_charAnthro, true, pistolM,
                                                m_pistolMetrics.underbarrelAabb, FingerGraspStyle::ThumbForward);
                    }
                    lArmLocked = true;
                } else {
                    m_pistolIkSmooth *= std::exp(-20.0f * safeDt);
                }

                hasAuditPistol = true; auditPistolM = pistolM; auditPistolMask = pIgnMask;
                auditPistolInHand = (rGripWeight > 0.70f); auditPistolHolstered = false; auditPistolGripLoc = pGripLoc;
                auditPistolIsReloading = isReloading; auditPistolActU = actU;
                if (!(tact == cybr::motion::TacticalAction::LootPickup && actU < 0.56f)) {
                    const glm::vec3 curRP = palmWorld(m_rHandJoint, m_rMidJoint, rPalmW);
                    const glm::vec3 expRP = glm::vec3(pistolM * glm::vec4(pGripLoc, 1.0f));
                    m_colDebug.recordHandGripError(curRP, expRP, "R_Hand vs 2011_Grip", stateLabel());
                    if (effPMode == 2 && pistolTwoHand && m_pistolIkSmooth >= 0.995f) {
                        const glm::vec3 curLP = palmWorld(m_lHandJoint, m_lMidJoint, lPalmW);
                        const glm::vec3 expLP = glm::vec3(pistolM * glm::vec4(m_pistolMetrics.leftPistolSupportPalmLocal(m_charAnthro), 1.0f));
                        m_colDebug.recordHandGripError(curLP, expLP, "L_Hand vs 2011_Support", stateLabel());
                    } else if (effPMode == 3 && m_pistolIkSmooth >= 0.995f) {
                        const glm::vec3 curLP = palmWorld(m_lHandJoint, m_lMidJoint, lPalmW);
                        const glm::vec3 expLP = glm::vec3(pistolM * glm::vec4(m_pistolMetrics.leftInspectCradlePalmLocal(m_charAnthro), 1.0f));
                        m_colDebug.recordHandGripError(curLP, expLP, "L_Hand vs 2011_Cradle", stateLabel());
                    }
                }

                if (effPMode == 2 && m_cmdWeapon.weaponType == cybr::motion::WeaponType::Pistol) {
                    flashVisibleNow   = (m_muzzleFlashTimer > 0.001f);
                    activeMuzzleValid = true;
                    activeMuzzleMat   = pistolM * glm::translate(glm::mat4(1.0f), m_pistolMetrics.muzzleTipLocal());
                    activeMuzzleTipW  = glm::vec3(activeMuzzleMat[3]);
                    activeMuzzleDirW  = xAxis;
                    activeEjectW      = glm::vec3(pistolM * glm::vec4(m_pistolMetrics.ejectionPortLocal(), 1.0f));
                    activeWeaponRgtW  = zAxis;
                    activeWeaponUpW   = yAxis;
                }
            } else if (effPMode == 4) {
                m_hasPistolSmooth = false;
                m_pistolIkSmooth = 0.0f;
                const glm::mat4 holM = computeDropLegHolsterM();
                hasAuditPistol = true; auditPistolM = holM; auditPistolMask = 0u;
                auditPistolInHand = false; auditPistolHolstered = true;
                auditPistolIsReloading = false; auditPistolActU = 0.0f;
            } else if (m_pistolWasVisible || (street && m_firstPose)) {
                m_hasPistolSmooth = false;
                m_pistolIkSmooth = 0.0f;
                scene.setDynamicPropTransform(scene.actionPistolProp(), hideM, false, false);
                updatePistolMechanicalSubparts(hideM, false, false, false, 0.0f);
                m_pistolWasVisible = false;
            } else {
                m_hasPistolSmooth = false;
                m_pistolIkSmooth = 0.0f;
            }
        }

        } // end 3rd-person weapon placement (!fpStreetViewmodel)
        scene.setPathTracedOptic(ptOptic);

        // SHARED AAA BALLISTICS, IMPACT SPARKS, BRASS SHELL EJECTION, MUZZLE FLASH, SUPERSONIC TRACER & MUZZLE LIGHT!
        if (m_shotFiredPending) {
            m_shotFiredPending = false;
            if (activeMuzzleValid) {
                auto& fx=m_effects[m_effectCursor++%m_effects.size()];
                fx={};
                fx.angle=static_cast<float>(tel.weaponShotsFired)*1.93f;
                auto nextVfxRand = [&]() -> f32 {
                    m_shotRng = m_shotRng * 1664525u + 1013904223u;
                    return static_cast<f32>((m_shotRng >> 8) & 0xFFFFu) * (1.0f / 65535.0f);
                };
                const auto wt = m_cmdWeapon.weaponType;
                const bool isShotgun = (wt == cybr::motion::WeaponType::Shotgun);
                const bool isPistol  = (wt == cybr::motion::WeaponType::Pistol);
                const int pellets = isShotgun ? 7 : 1;
                const f32 spreadDeg = isShotgun
                    ? glm::mix(4.2f, 2.2f, m_adsAlpha)
                    : (isPistol ? glm::mix(1.5f, 0.22f, m_adsAlpha) : glm::mix(1.1f, 0.14f, m_adsAlpha));

                // Undo this frame's recoil kick on the ballistic aim ray so cold first shots hit dead-center on the crosshair!
                glm::vec3 shotCamFwd = camFwdW;
                glm::vec3 shotCamUp  = camUpW;
                if (street && hasCamBasis && std::abs(m_shotPitchKickRad) > 1e-5f) {
                    const glm::quat unKick = glm::angleAxis(-m_shotPitchKickRad, camRgtW);
                    shotCamFwd = glm::normalize(unKick * camFwdW);
                    shotCamUp  = glm::normalize(unKick * camUpW);
                }
                const glm::vec3 camRayOrig = (street && hasCamBasis)
                    ? (camera->position + shotCamFwd * 0.28f)
                    : activeMuzzleTipW;
                const glm::vec3 camDir = (street && hasCamBasis) ? shotCamFwd : activeMuzzleDirW;
                const glm::vec3 camRgt = (street && hasCamBasis) ? camRgtW : activeWeaponRgtW;
                const glm::vec3 camUp  = (street && hasCamBasis) ? shotCamUp  : activeWeaponUpW;

                // Reconcile reticle ray against real muzzle bore trajectory (0.35m convergence avoids close-wall parallax!)
                const PhysicsRayHit aimWorldH = physics.raycast(scene, camRayOrig, camDir, 165.0f, true,nullptr,0,false,false,!m_vehicles);
                const VehicleRayHit aimVehH = m_vehicles ? m_vehicles->raycastVehicles(camRayOrig, camDir, 165.0f) : VehicleRayHit{};
                f32 aimTargetDist = 140.0f;
                if (aimWorldH.hit) aimTargetDist = std::min(aimTargetDist, aimWorldH.distance);
                if (aimVehH.hit) aimTargetDist = std::min(aimTargetDist, aimVehH.distance);
                const glm::vec3 aimTargetW = camRayOrig + camDir * std::max(0.35f, aimTargetDist);
                const glm::vec3 muzzleToTarget = aimTargetW - activeMuzzleTipW;
                const f32 mDist = glm::length(muzzleToTarget);
                const glm::vec3 boreAimDir = (mDist > 0.25f && glm::dot(muzzleToTarget / mDist, camDir) > 0.65f)
                    ? (muzzleToTarget / mDist)
                    : camDir;
                const PhysicsRayHit muzzleBlock = physics.raycast(scene, activeMuzzleTipW - activeMuzzleDirW * 0.14f, activeMuzzleDirW, 0.85f, true);
                const bool blockedCover = muzzleBlock.hit && (muzzleBlock.distance < mDist * 0.72f);
                // One world-space segment for the gameplay query and visible streak.
                const glm::vec3 rayOrigin=blockedCover?activeMuzzleTipW-activeMuzzleDirW*.14f:activeMuzzleTipW;
                const glm::vec3 baseDir=blockedCover?activeMuzzleDirW:boreAimDir;
                const auto side=camRgt-baseDir*glm::dot(camRgt,baseDir);
                const auto baseRgt=glm::normalize(glm::length(side)>.001f?side:glm::cross(camUp,baseDir));
                const auto baseUp=glm::normalize(glm::cross(baseDir,baseRgt));

                PhysicsRayHit bestHit{};
                bestHit.distance = 180.0f;
                glm::vec3 leadEndW = rayOrigin + baseDir * 95.0f;

                // Coalesce 12ga shotgun pellets spatially + by surface normal so corners/doorways NEVER average into mid-air,
                // and coalesce shotgun vehicle hits so 7 pellets don't rocket-heave parked cars 7x!
                struct ShotgunGroup {
                    Entity entity = INVALID_ENTITY;
                    i32 doorIndex = -1;
                    glm::vec3 sumPt{0.0f};
                    glm::vec3 sumNorm{0.0f};
                    glm::vec3 sumDir{0.0f};
                    glm::vec3 seedPt{0.0f};
                    glm::vec3 seedNorm{0.0f, 1.0f, 0.0f};
                    f32 minDist = 1e9f;
                    u32 count = 0u;
                };
                std::array<ShotgunGroup, 8> sgGroups{};
                u32 sgGroupCount = 0u;
                std::array<VehicleRayHit, 4> sgVehHits{};
                std::array<glm::vec3, 4> sgVehDirs{};
                u32 sgVehCount = 0u;
                bool bestHitWasMetalOrVeh = false;

                for (int pi = 0; pi < pellets; ++pi) {
                    const f32 rad = (pi == 0 && !isShotgun)
                        ? (glm::radians(spreadDeg) * (0.25f + 0.75f * m_reticleSpread) * std::sqrt(nextVfxRand()))
                        : (glm::radians(spreadDeg) * std::sqrt(nextVfxRand()));
                    const f32 ang = nextVfxRand() * glm::two_pi<f32>();
                    const glm::vec3 pDir = glm::normalize(
                        baseDir + (baseRgt * std::cos(ang) + baseUp * std::sin(ang)) * std::tan(rad));
                    const PhysicsRayHit hit = physics.raycast(scene, rayOrigin, pDir, 165.0f, true,nullptr,0,false,false,!m_vehicles);
                    const VehicleRayHit vHit = m_vehicles ? m_vehicles->raycastVehicles(rayOrigin, pDir, 165.0f) : VehicleRayHit{};
                    const bool useVehicleHit = vHit.hit && (!hit.hit || vHit.distance < hit.distance);
                    float limit=useVehicleHit?vHit.distance:hit.hit?hit.distance:165.f;
                    if(m_people && m_people->contact(rayOrigin,pDir,limit)){
                        if(pi==0) leadEndW=rayOrigin+pDir*limit;
                        continue;
                    }
                    if (useVehicleHit) {
                        if (pi == 0) leadEndW = vHit.point;
                        if (!bestHit.hit || vHit.distance < bestHit.distance) {
                            bestHit.hit = true;
                            bestHit.entity = INVALID_ENTITY;
                            bestHit.doorIndex = -1;
                            bestHit.distance = vHit.distance;
                            bestHit.point = vHit.point;
                            bestHit.normal = vHit.normal;
                            bestHitWasMetalOrVeh = true;
                        }
                        if (isShotgun) {
                            bool foundVeh = false;
                            for (u32 vi = 0; vi < sgVehCount; ++vi) {
                                if (sgVehHits[vi].vehicleIndex == vHit.vehicleIndex && sgVehHits[vi].partKind == vHit.partKind) {
                                    foundVeh = true; break;
                                }
                            }
                            if (!foundVeh && sgVehCount < sgVehHits.size()) {
                                sgVehHits[sgVehCount] = vHit;
                                sgVehDirs[sgVehCount] = pDir;
                                ++sgVehCount;
                            }
                        } else {
                            m_vehicles->onBulletHitVehicle(vHit, pDir, static_cast<u8>(wt), scene, m_weaponAudio, m_destruction);
                        }
                    } else if (hit.hit) {
                        if (pi == 0) leadEndW = hit.point;
                        if (!bestHit.hit || hit.distance < bestHit.distance) {
                            bestHit = hit;
                            bestHitWasMetalOrVeh = false;
                            if (hit.entity != INVALID_ENTITY && scene.registry().has<MeshRenderer>(hit.entity)) {
                                const auto& bmr = scene.registry().get<MeshRenderer>(hit.entity);
                                if (bmr.materialId < scene.materials().size()) {
                                    const auto& bm = scene.materials()[bmr.materialId];
                                    const u32 btag = (bm.gpu.gltfAuthored >> 8u) & 0xFFu;
                                    bestHitWasMetalOrVeh = (bm.gpu.metallic > 0.35f || btag == 15u || btag == 1u || btag == 4u || btag == 45u || btag == 47u);
                                }
                            }
                        }
                        // Gunshot breach on HINGED architectural doors ONLY (never fling sliding patio doors open when shooting their glass!)
                        if ((!isShotgun || pi == 0) && hit.doorIndex >= 0 && static_cast<std::size_t>(hit.doorIndex) < scene.interactiveDoors().size()) {
                            const auto& door = scene.interactiveDoors()[static_cast<std::size_t>(hit.doorIndex)];
                            const bool hitDoorGlass = (door.glassSubEntryIdx < door.prop.entries.size() &&
                                                       door.prop.entries[door.glassSubEntryIdx].entity == hit.entity);
                            if (door.kind == Scene::DoorKind::Hinged && !hitDoorGlass &&
                                scene.breachInteractiveDoor(static_cast<u32>(hit.doorIndex), pDir)) {
                                m_weaponAudio.playDoorBreach();
                            }
                        }
                        // Impart mass-scaled ballistic momentum to any dynamic RigidBody target!
                        if (hit.entity != INVALID_ENTITY && scene.registry().has<RigidBody>(hit.entity)) {
                            auto& rb = scene.registry().get<RigidBody>(hit.entity);
                            if (!rb.isStatic && !rb.isKinematic) {
                                const f32 massScale = std::clamp(rb.invMass * 2.5f, 0.08f, 1.25f);
                                const f32 imp = (isShotgun ? 1.1f : (isPistol ? 2.6f : 3.8f)) * massScale;
                                rb.velocity += pDir * imp + glm::vec3(0.0f, 0.25f * massScale, 0.0f);
                                rb.angularVelocity += glm::vec3(-pDir.z, 0.35f, pDir.x) * (imp * 0.8f);
                            }
                        }
                        // Real zero-TLAS-rebuild destructive bullet holes, shattering glass & flying debris!
                        if (m_destruction) {
                            if (isShotgun && hit.entity != INVALID_ENTITY) {
                                u32 gi = sgGroupCount;
                                for (u32 k = 0; k < sgGroupCount; ++k) {
                                    if (sgGroups[k].entity == hit.entity && sgGroups[k].doorIndex == hit.doorIndex &&
                                        glm::distance(sgGroups[k].seedPt, hit.point) < 0.18f &&
                                        glm::dot(sgGroups[k].seedNorm, hit.normal) > 0.80f) {
                                        gi = k; break;
                                    }
                                }
                                if (gi == sgGroupCount && sgGroupCount < sgGroups.size()) {
                                    sgGroups[sgGroupCount].entity = hit.entity;
                                    sgGroups[sgGroupCount].doorIndex = hit.doorIndex;
                                    sgGroups[sgGroupCount].seedPt = hit.point;
                                    sgGroups[sgGroupCount].seedNorm = hit.normal;
                                    ++sgGroupCount;
                                }
                                if (gi < sgGroupCount) {
                                    auto& g = sgGroups[gi];
                                    g.sumPt += hit.point;
                                    g.sumNorm += hit.normal;
                                    g.sumDir += pDir;
                                    g.minDist = std::min(g.minDist, hit.distance);
                                    ++g.count;
                                }
                            } else {
                                m_destruction->onBulletHit(scene, physics, m_weaponAudio, hit, pDir, static_cast<u8>(wt), m_vehicles);
                            }
                        }
                    }
                }
                if (isShotgun && m_vehicles && sgVehCount > 0u) {
                    for (u32 vi = 0; vi < sgVehCount; ++vi) {
                        m_vehicles->onBulletHitVehicle(sgVehHits[vi], sgVehDirs[vi], static_cast<u8>(wt), scene, m_weaponAudio, m_destruction);
                    }
                }
                if (isShotgun && m_destruction && sgGroupCount > 0u) {
                    for (u32 k = 0; k < sgGroupCount; ++k) {
                        const auto& g = sgGroups[k];
                        if (g.count == 0u) continue;
                        PhysicsRayHit avgHit{};
                        avgHit.hit = true;
                        avgHit.entity = g.entity;
                        avgHit.doorIndex = g.doorIndex;
                        avgHit.distance = g.minDist;
                        avgHit.point = g.sumPt / static_cast<f32>(g.count);
                        avgHit.normal = (glm::dot(g.sumNorm, g.sumNorm) > 1e-6f) ? glm::normalize(g.sumNorm) : -baseDir;
                        const glm::vec3 avgDir = (glm::dot(g.sumDir, g.sumDir) > 1e-6f) ? glm::normalize(g.sumDir) : baseDir;
                        m_destruction->onShotgunBlast(scene, physics, m_weaponAudio, avgHit, avgDir, g.count);
                    }
                }

                if (bestHit.hit) {
                    fx.m_impactPos      = bestHit.point + bestHit.normal * 0.008f;
                    fx.m_impactNorm     = (glm::length(bestHit.normal) > 0.1f) ? glm::normalize(bestHit.normal) : upRef;
                    fx.m_impactDur      = isShotgun ? 0.135f : 0.105f;
                    // Cartoon frozen 5-spike yellow star retired — real ballistic sparks in TireTraces/fx_clouds.glsl handle all metal/vehicle/concrete flashes!
                    fx.m_impactTimer    = 0.0f;
                    fx.m_impactScale    = isShotgun ? 1.55f : (isPistol ? 0.92f : 1.18f);
                    m_hitMarkerTimer = 0.14f;
                    if (!m_destruction) m_weaponAudio.playImpact(bestHit.distance);
                }

                // Launch supersonic ballistic tracer from real 3D muzzle straight to impact point (never penetrates walls!)
                const glm::vec3 toEnd = leadEndW - rayOrigin;
                const f32 trDist = glm::length(toEnd);
                fx.m_tracerOrigin = rayOrigin;
                fx.m_tracerDir    = (trDist > 0.25f) ? (toEnd / trDist) : baseDir;
                fx.m_tracerDist   = std::max(0.5f, trDist);
                fx.m_tracerDur    = std::clamp(fx.m_tracerDist / 230.0f, 0.032f, 0.078f);
                fx.m_tracerTimer  = fx.m_tracerDur;

                // Eject spinning brass shell casing from real ejection port with realistic bounce lifetime!
                if (!scene.shellCasingProp().entries.empty()) {
                    fx.m_shellPos   = activeEjectW;
                    fx.m_shellVel   = activeWeaponRgtW * (1.75f + 0.65f * nextVfxRand())
                                 + activeWeaponUpW  * (1.25f + 0.50f * nextVfxRand())
                                 - activeMuzzleDirW * (0.40f + 0.35f * nextVfxRand())
                                 + velocity * 0.45f;
                    fx.m_shellEuler = glm::vec3(nextVfxRand() * 6.28f, nextVfxRand() * 6.28f, nextVfxRand() * 6.28f);
                    fx.m_shellSpin  = glm::vec3(16.0f + 12.0f * nextVfxRand(), 22.0f + 14.0f * nextVfxRand(), 28.0f + 16.0f * nextVfxRand());
                    fx.m_shellTimer = 2.15f;
                }
            }
        }

        const glm::mat4 vfxParkM = hideM * glm::scale(glm::mat4(1.0f), glm::vec3(0.001f));
        if (flashVisibleNow && activeMuzzleValid && !scene.muzzleFlashProp().entries.empty()) {
            const auto wt = m_cmdWeapon.weaponType;
            const f32 maxDur  = (wt == cybr::motion::WeaponType::Shotgun) ? 0.072f : ((wt == cybr::motion::WeaponType::Pistol) ? 0.048f : 0.056f);
            const f32 life01  = std::clamp(m_muzzleFlashTimer / std::max(0.01f, maxDur), 0.0f, 1.0f);
            const f32 spinRad = static_cast<f32>(tel.weaponShotsFired) * 1.31f + m_muzzleFlashTimer * 42.0f;
            const f32 baseS   = (wt == cybr::motion::WeaponType::Shotgun) ? 1.38f : ((wt == cybr::motion::WeaponType::Pistol) ? 0.62f : 0.92f);
            const f32 fpTight = (firstPerson && m_adsAlpha > 0.5f) ? 0.78f : 1.0f;
            const f32 fScale  = baseS * fpTight * (0.48f + 0.65f * life01);
            glm::mat4 flashM = activeMuzzleMat
                * glm::rotate(glm::mat4(1.0f), spinRad, glm::vec3(1.0f, 0.0f, 0.0f))
                * glm::scale(glm::mat4(1.0f), glm::vec3(fScale));
            if (m_vfxParkClearVer != scene.clearVersion()) {
                m_vfxParkClearVer = scene.clearVersion();
                m_flashParked = false;
                for (auto& fx : m_effects) { fx.lineParked = fx.burstParked = fx.fragmentParked = false; }
            }
            scene.setDynamicPropTransform(scene.muzzleFlashProp(), flashM, true, false);
            m_flashParked = false;
        } else if (!scene.muzzleFlashProp().entries.empty()) {
            if (m_vfxParkClearVer != scene.clearVersion()) {
                m_vfxParkClearVer = scene.clearVersion();
                m_flashParked = false;
                for (auto& fx : m_effects) { fx.lineParked = fx.burstParked = fx.fragmentParked = false; }
            }
            if (!m_flashParked) {
                scene.setDynamicPropTransform(scene.muzzleFlashProp(), vfxParkM, street, false);
                m_flashParked = true;
            }
        }

        for(size_t slot=0;slot<m_effects.size();++slot){
            auto& fx=m_effects[slot];
            auto& geometry=scene.effects[slot];
            auto& line=slot?geometry.line:scene.tracerBoltProp();
            auto& burst=slot?geometry.burst:scene.bulletImpactProp();
            auto& fragment=slot?geometry.fragment:scene.shellCasingProp();
            if (fx.m_tracerTimer > 0.001f && fx.m_tracerDist > 1.0f && !line.entries.empty()) {
                const f32 uTr = 1.0f - std::clamp(fx.m_tracerTimer / std::max(0.01f, fx.m_tracerDur), 0.0f, 1.0f);
                const f32 travel = std::min(fx.m_tracerDist - 0.38f, 0.55f + uTr * std::min(fx.m_tracerDist, 42.0f));
                const glm::vec3 trPos = fx.m_tracerOrigin + fx.m_tracerDir * std::max(0.45f, travel);
                glm::vec3 tx = glm::normalize(fx.m_tracerDir);
                glm::vec3 refUp = (std::abs(glm::dot(tx, upRef)) > 0.96f) ? glm::vec3(1.0f, 0.0f, 0.0f) : upRef;
                glm::vec3 tz = glm::normalize(glm::cross(tx, refUp));
                glm::vec3 ty = glm::normalize(glm::cross(tz, tx));
                glm::mat4 trM(1.0f);
                trM[0] = glm::vec4(tx, 0.0f); trM[1] = glm::vec4(ty, 0.0f); trM[2] = glm::vec4(tz, 0.0f); trM[3] = glm::vec4(trPos, 1.0f);
                scene.setDynamicPropTransform(line, trM, true, false);
                fx.lineParked = false;
            } else if (!line.entries.empty() && !fx.lineParked) {
                scene.setDynamicPropTransform(line, vfxParkM, street, false);
                fx.lineParked = true;
            }

            // Legacy rigid 5-spike yellow impact star retired: keep parked hidden (real sparks run in TireTraces/fx_clouds.glsl).
            if (!burst.entries.empty() && !fx.burstParked) {
                scene.setDynamicPropTransform(burst, vfxParkM, false, false);
                fx.burstParked = true;
            }

            if (fx.m_shellTimer > 0.001f && !fragment.entries.empty()) {
                fx.m_shellTimer = std::max(0.0f, fx.m_shellTimer - safeDt);
                fx.m_shellVel.y -= 9.81f * safeDt;
                const auto end=fx.m_shellPos+fx.m_shellVel*safeDt;
                const auto contact=physics.sweepCamera(scene,fx.m_shellPos,end,.009f);
                fx.m_shellEuler += fx.m_shellSpin * safeDt;
                if(!contact.hit) fx.m_shellPos=end;
                else {
                    const auto n=contact.normal;
                    fx.m_shellPos+=glm::normalize(end-fx.m_shellPos+glm::vec3(0,1e-9f,0))*contact.distance+n*.0005f;
                    const float vn=glm::dot(fx.m_shellVel,n);
                    if(vn<0) fx.m_shellVel=.65f*(fx.m_shellVel-vn*n)-.38f*vn*n;
                    fx.m_shellSpin  *= 0.55f;
                }
                glm::mat4 shM = glm::translate(glm::mat4(1.0f), fx.m_shellPos)
                              * glm::mat4_cast(glm::quat(fx.m_shellEuler));
                const bool stillActive = fx.m_shellTimer > 0.001f;
                scene.setDynamicPropTransform(fragment, stillActive ? shM : vfxParkM, street || stillActive, !fx.fresh && stillActive);
                fx.fragmentParked = !stillActive;
            } else if (!fragment.entries.empty() && !fx.fragmentParked) {
                scene.setDynamicPropTransform(fragment, vfxParkM, street, false);
                fx.fragmentParked = true;
            }

            fx.fresh=false;
        }
        const i32 mlIdx = scene.muzzleLightIndex();
        if (mlIdx >= 0 && static_cast<std::size_t>(mlIdx) < scene.dynamicLights().size()) {
            auto& dl = scene.dynamicLights()[static_cast<std::size_t>(mlIdx)];
            const bool emitLight = flashVisibleNow && activeMuzzleValid;
            // In bright open-world daylight, keep intensity <= 23000 cd (< 0.25 * sunIntensity) so SPEC_FAST_PATH stays ON (0 ReSTIR_DI_Init cost!)
            const f32 peakCd = street ? 22500.0f : 96000.0f;
            dl.posRadius      = glm::vec4(emitLight ? (activeMuzzleTipW + activeMuzzleDirW * 0.14f) : glm::vec3(0.0f, -10.0f, 0.0f), 0.09f);
            dl.colorIntensity = glm::vec4(1.00f, 0.64f, 0.18f, emitLight ? (peakCd * std::clamp(m_muzzleFlashTimer / 0.060f, 0.0f, 1.0f)) : 0.0f);
        }

        // 3B. CONTINUOUS RUNTIME BODY SELF-CLIPPING GUARD (PROGRESSIVE SMOOTH BLEND, ORIENTATION-PRESERVING PASSES!):
        //     Unlocked arms smoothly blend depenetration outward (ZERO threshold pops!); LOCKED arms smoothly flare elbows outward!
        if (!tel.isKo) {
            bool anyArmFixed = false;
            const glm::vec3 chestC = (m_spine2Joint >= 0) ? jointWorldPos(m_spine2Joint) : (position + glm::vec3(0.0f, 1.24f, 0.0f));
            const f32 preArmMargin = tel.isGetup ? 0.032f : 0.018f;
            for (int armPass = 0; armPass < 8; ++armPass) {
                m_colDebug.rig.updateFromSkeleton(skel, charRootM, m_charAnthro);
                bool moved = false;
                {
                    const glm::vec3 pushL = m_colDebug.computeArmSelfDepenetration(true, !lArmLocked, preArmMargin);
                    const f32 pLenL = glm::length(pushL);
                    const f32 threshL = lArmLocked ? 0.012f : 0.002f;
                    const f32 wDepL = smooth01(threshL, threshL + 0.018f, pLenL);
                    if (wDepL > 0.02f) {
                        const glm::vec3 curL = palmWorld(m_lHandJoint, m_lMidJoint, lPalmW);
                        glm::vec3 outElbL = (m_lForeJoint >= 0) ? (jointWorldPos(m_lForeJoint) - chestC) : (-charRightW);
                        if (glm::length(outElbL) < 0.05f) outElbL = -charRightW;
                        const glm::vec3 tgtL = lArmLocked ? curL : (curL + pushL);
                        const glm::vec3 poleOutL = lArmLocked
                            ? glm::normalize(-charRightW * 0.88f + glm::normalize(pushL) * 0.48f)
                            : glm::normalize(glm::normalize(outElbL) * 0.60f + glm::normalize(pushL) * 0.40f);
                        glm::vec3 fSavedL(0.0f), nSavedL(0.0f);
                        if (m_lHandJoint >= 0) {
                            const glm::mat3 hw = glm::mat3(charRootM) * orthonormalMat3(skel.joints[static_cast<std::size_t>(m_lHandJoint)].worldMatrix);
                            fSavedL = hw[1]; nSavedL = hw[2];
                        }
                        if (lArmLocked) {
                            blendArmAndHand(m_lArmJoint, m_lForeJoint, m_lHandJoint, m_lMidJoint, tgtL, poleOutL, fSavedL, nSavedL, wDepL);
                        } else {
                            const glm::quat qArm0  = skel.joints[static_cast<std::size_t>(m_lArmJoint)].localRotation;
                            const glm::quat qFore0 = skel.joints[static_cast<std::size_t>(m_lForeJoint)].localRotation;
                            solveTwoBoneArmIK(skel, charRootM, m_lArmJoint, m_lForeJoint, m_lHandJoint, m_lMidJoint, tgtL, poleOutL, nullptr);
                            if (wDepL < 0.99f) {
                                auto slerpS = [wDepL](const glm::quat& a, glm::quat b) {
                                    if (glm::dot(a, b) < 0.0f) b = -b;
                                    return glm::normalize(glm::slerp(a, b, wDepL));
                                };
                                skel.joints[static_cast<std::size_t>(m_lArmJoint)].localRotation  = slerpS(qArm0,  skel.joints[static_cast<std::size_t>(m_lArmJoint)].localRotation);
                                skel.joints[static_cast<std::size_t>(m_lForeJoint)].localRotation = slerpS(qFore0, skel.joints[static_cast<std::size_t>(m_lForeJoint)].localRotation);
                                skel.updateWorldFromLocalPose();
                            }
                        }
                        moved = anyArmFixed = true;
                    }
                }
                {
                    const glm::vec3 pushR = m_colDebug.computeArmSelfDepenetration(false, !rArmLocked, preArmMargin);
                    const f32 pLenR = glm::length(pushR);
                    const f32 threshR = rArmLocked ? 0.012f : 0.002f;
                    const f32 wDepR = smooth01(threshR, threshR + 0.018f, pLenR);
                    if (wDepR > 0.02f) {
                        const glm::vec3 curR = palmWorld(m_rHandJoint, m_rMidJoint, rPalmW);
                        glm::vec3 outElbR = (m_rForeJoint >= 0) ? (jointWorldPos(m_rForeJoint) - chestC) : (+charRightW);
                        if (glm::length(outElbR) < 0.05f) outElbR = +charRightW;
                        const glm::vec3 tgtR = rArmLocked ? curR : (curR + pushR);
                        const glm::vec3 poleOutR = rArmLocked
                            ? glm::normalize(+charRightW * 0.88f + glm::normalize(pushR) * 0.48f)
                            : glm::normalize(glm::normalize(outElbR) * 0.60f + glm::normalize(pushR) * 0.40f);
                        glm::vec3 fSavedR(0.0f), nSavedR(0.0f);
                        if (m_rHandJoint >= 0) {
                            const glm::mat3 hw = glm::mat3(charRootM) * orthonormalMat3(skel.joints[static_cast<std::size_t>(m_rHandJoint)].worldMatrix);
                            fSavedR = hw[1]; nSavedR = hw[2];
                        }
                        if (rArmLocked) {
                            blendArmAndHand(m_rArmJoint, m_rForeJoint, m_rHandJoint, m_rMidJoint, tgtR, poleOutR, fSavedR, nSavedR, wDepR);
                        } else {
                            const glm::quat qArm0  = skel.joints[static_cast<std::size_t>(m_rArmJoint)].localRotation;
                            const glm::quat qFore0 = skel.joints[static_cast<std::size_t>(m_rForeJoint)].localRotation;
                            solveTwoBoneArmIK(skel, charRootM, m_rArmJoint, m_rForeJoint, m_rHandJoint, m_rMidJoint, tgtR, poleOutR, nullptr);
                            if (wDepR < 0.99f) {
                                auto slerpS = [wDepR](const glm::quat& a, glm::quat b) {
                                    if (glm::dot(a, b) < 0.0f) b = -b;
                                    return glm::normalize(glm::slerp(a, b, wDepR));
                                };
                                skel.joints[static_cast<std::size_t>(m_rArmJoint)].localRotation  = slerpS(qArm0,  skel.joints[static_cast<std::size_t>(m_rArmJoint)].localRotation);
                                skel.joints[static_cast<std::size_t>(m_rForeJoint)].localRotation = slerpS(qFore0, skel.joints[static_cast<std::size_t>(m_rForeJoint)].localRotation);
                                skel.updateWorldFromLocalPose();
                            }
                        }
                        moved = anyArmFixed = true;
                    }
                }
                if (!moved) break;
            }
            if (anyArmFixed) ++m_colDebug.autoDepenArmFrames;
        }

        // Temporal finger joint quaternion damper (eliminates ALL 1-frame finger preset & OBB grasp pops!)
        {
            const f32 aFing = 1.0f - std::exp(-20.0f * safeDt);
            for (int side = 0; side < 2; ++side) {
                const auto& table = (side == 0) ? m_lFingerJoints : m_rFingerJoints;
                for (int fi = 0; fi < 5; ++fi) {
                    for (int pi = 0; pi < 3; ++pi) {
                        const i32 ji = table[fi][pi];
                        if (ji < 0 || static_cast<std::size_t>(ji) >= skel.joints.size()) continue;
                        glm::quat qTgt = glm::normalize(skel.joints[static_cast<std::size_t>(ji)].localRotation);
                        if (m_hasPrevFingers) {
                            glm::quat qPrev = m_prevFingerRot[side][fi][pi];
                            if (glm::dot(qPrev, qTgt) < 0.0f) qTgt = -qTgt;
                            qTgt = glm::normalize(glm::slerp(qPrev, qTgt, aFing));
                            skel.joints[static_cast<std::size_t>(ji)].localRotation = qTgt;
                        }
                        m_prevFingerRot[side][fi][pi] = qTgt;
                    }
                }
            }
            m_hasPrevFingers = true;
            skel.updateWorldFromLocalPose();
        }

        // Pillar #4: 3D Eye-Lead Gaze Saccades (Eye_L_eyeball & Eye_R_eyeball look toward active interaction/aim target)
        {
            const glm::vec3 headW = (m_headJoint >= 0) ? jointWorldPos(m_headJoint) : headWorldPos;
            glm::vec3 gazeTargetW = headW + activeGazeAimW * 6.5f;
            if (tact == cybr::motion::TacticalAction::TerminalInteract) {
                gazeTargetW = m_cmdTactical.hasInteractTarget
                    ? m_cmdTactical.interactTargetW
                    : (position + charFwdW * 1.1f + glm::vec3(0.0f, 1.32f, 0.0f));
            } else if (tact == cybr::motion::TacticalAction::LootPickup) {
                gazeTargetW = m_cmdTactical.hasInteractTarget
                    ? m_cmdTactical.interactTargetW
                    : (position + charFwdW * 0.9f + glm::vec3(0.0f, 0.62f, 0.0f));
            } else if (tact == cybr::motion::TacticalAction::InspectItem) {
                gazeTargetW = (hasAuditPistol ? glm::vec3(auditPistolM[3]) : rPalmW);
            } else if (isReloading && hasAuditRifle) {
                gazeTargetW = glm::mix(glm::vec3(auditRifleM[3]), lPalmW, 0.45f);
            } else if (tact == cybr::motion::TacticalAction::RopeSwing ||
                       tact == cybr::motion::TacticalAction::ZiplineRide ||
                       tact == cybr::motion::TacticalAction::LedgeHangMantle) {
                gazeTargetW = (lPalmW + rPalmW) * 0.5f + upRef * 0.16f;
            } else if (tact == cybr::motion::TacticalAction::SeatedDrive) {
                const glm::vec3 carFwdW(-std::cos(m_carYawRad), 0.08f, std::sin(m_carYawRad));
                gazeTargetW = headW + carFwdW * 8.0f;
            } else if (tact == cybr::motion::TacticalAction::EnterCar || tact == cybr::motion::TacticalAction::ExitCar) {
                gazeTargetW = chargerDoorWaitWorld() + upRef * 1.15f;
            }
            m_secondary.stepEyeGaze(skel, charRootM, gazeTargetW, safeDt);
            skel.updateWorldFromLocalPose();
        }

        const auto& bpSnap = m_ragdoll->session().latestBodyPose();
        const f32 lFlY = bpSnap.valid ? bpSnap.leftGroundY  : m_ragdoll->lastFloorY();
        const f32 rFlY = bpSnap.valid ? bpSnap.rightGroundY : m_ragdoll->lastFloorY();
        const bool isSeatedOrAir = tel.isAirborne || tel.isKo || tel.isGetup || tel.isSliding ||
            tel.parkourMode == "ladder" || tel.parkourMode == "mantle" || tel.parkourMode == "vault" || tel.parkourMode == "roll" ||
            tact == cybr::motion::TacticalAction::EnterCar || tact == cybr::motion::TacticalAction::SeatedDrive ||
            tact == cybr::motion::TacticalAction::ExitCar || tact == cybr::motion::TacticalAction::AcroBackFlip ||
            tact == cybr::motion::TacticalAction::AcroFrontFlip || tact == cybr::motion::TacticalAction::AcroSideCartwheel ||
            tact == cybr::motion::TacticalAction::WallRunLeft || tact == cybr::motion::TacticalAction::WallRunRight ||
            tact == cybr::motion::TacticalAction::LedgeHangMantle || tact == cybr::motion::TacticalAction::RopeSwing ||
            tact == cybr::motion::TacticalAction::ZiplineRide || tact == cybr::motion::TacticalAction::DiveShoot;

        // 3B-KINETIC: Smooth command-driven turn-banking, sprint drive, landing knee absorption & idle breath (zero 50 Hz finite-diff jitter!)
        {
            const f32 spdXZ = std::clamp(tel.speed, 0.0f, 6.5f);
            const f32 yawRateCmd = std::clamp(m_cmdWzTgt, -4.5f, 4.5f);
            const f32 cmdSpdTgt  = std::hypot(m_cmdVTgt, m_cmdVyTgt);
            const f32 accelDriveRaw = std::clamp((cmdSpdTgt - spdXZ) * 2.2f, -6.0f, 6.0f);
            m_prevMoveYawRad = charYawRad;
            m_prevMoveVelXZ  = glm::vec2(velocity.x, velocity.z);
            m_hasPrevMoveYaw = true;
            const f32 aYaw = 1.0f - std::exp(-9.0f * safeDt);
            const f32 aAcc = 1.0f - std::exp(-8.0f * safeDt);
            m_yawRateSmooth  += (yawRateCmd    - m_yawRateSmooth)  * aYaw;
            m_accelFwdSmooth += (accelDriveRaw - m_accelFwdSmooth) * aAcc;
            const bool landing=m_wasAirborneAnim && !isSeatedOrAir && m_prevAirVelY<-.8f;
            const int foot=m_footContact.tick(tel.leftFootGrfN,tel.rightFootGrfN,safeDt,
                                               !isSeatedOrAir,spdXZ,landing);
            if (foot >= 0 && scene.worldProfile().hasOutdoorFootsteps) {
                const int joint = foot == 0 ? m_lFootJoint : m_rFootJoint;
                const auto at = joint >= 0 ? jointWorldPos(joint) : position;
                const auto hit = physics.raycast(scene, at + glm::vec3(0, .15f, 0), glm::vec3(0, -1, 0), .54f, true);
                if (hit.hit && hit.normal.y > .55f) {
                    unsigned material = 0;
                    f32 waterY = 0.0f, creekDist = 999.0f;
                    const bool hasWorldWater = scene.activeWorldModule() &&
                        scene.activeWorldModule()->sampleWaterHeight(hit.point.x, hit.point.z, waterY, creekDist);
                    if (hasWorldWater) {
                        if (creekDist < 3.4f && hit.point.y < waterY + 0.08f) {
                            material = 5; // Stream water splash
                        } else if (hit.entity != INVALID_ENTITY && scene.registry().has<MeshRenderer>(hit.entity)) {
                            const auto mid = scene.registry().get<MeshRenderer>(hit.entity).materialId;
                            if (mid < scene.materials().size()) {
                                const auto& surface = scene.materials()[mid].name;
                                if (surface.find("Timber") != std::string::npos || surface.find("Bark") != std::string::npos || surface.find("Deadwood") != std::string::npos) material = 1;
                                else if (surface.find("Granite") != std::string::npos) material = 7;
                                else material = 4;
                            }
                        } else {
                            material = 4;
                        }
                    } else if (hit.entity != INVALID_ENTITY && scene.registry().has<MeshRenderer>(hit.entity)) {
                        const auto mid=scene.registry().get<MeshRenderer>(hit.entity).materialId;
                        if(mid<scene.materials().size()){
                            const auto& mat=scene.materials()[mid].gpu;
                            const unsigned tag=(mat.gltfAuthored>>8u)&255u;
                            material=tag==12?1:mat.metallic>.6f?3:
                                     (tag==9 || tag==10 || tag==16 || tag==17)?2:0;
                            const auto& surface=scene.materials()[mid].name;
                            if(surface.find("sand")!=std::string::npos || surface.find("Sand")!=std::string::npos)material=4;
                            else if(surface.find("Rug")!=std::string::npos || surface.find("Carpet")!=std::string::npos)material=6;
                            else if(surface.find("gravel")!=std::string::npos || surface.find("Gravel")!=std::string::npos)material=7;
                            else if(!material && scene.runtimeRainIntensity()>.08f &&
                                    !physics.raycast(scene,hit.point+glm::vec3(0,.04f,0),glm::vec3(0,1,0),30.f,true).hit)material=5;
                        }
                    }
                    m_weaponAudio.playFootstep(material,landing?.25f-.055f*m_prevAirVelY:
                                                .09f+.053f*spdXZ,foot==0);
                }
            }
            if (tel.isAirborne) {
                m_prevAirVelY = std::min(m_prevAirVelY, velocity.y);
            } else {
                if (m_wasAirborneAnim && !tel.isKo && !tel.isGetup) {
                    const f32 impact = std::clamp((-m_prevAirVelY - 0.8f) * 0.012f, 0.0f, 0.048f);
                    m_landCompressVel += impact * 14.0f;
                }
                m_prevAirVelY = 0.0f;
            }
            m_wasAirborneAnim = tel.isAirborne;
            settleLanding(m_landCompress,m_landCompressVel,safeDt);
            if (!isSeatedOrAir && spdXZ > 0.30f) {
                // Sync gait phase smoothly to real skeleton foot stride differential so hip sway & 1P weapon bob stay 100% locked to planted foot!
                if (m_lFootJoint >= 0 && m_rFootJoint >= 0) {
                    const glm::vec3 lfW = jointWorldPos(m_lFootJoint);
                    const glm::vec3 rfW = jointWorldPos(m_rFootJoint);
                    const f32 dFwd = glm::dot(lfW - rfW, charFwdW);
                    const f32 dUp  = (lfW.y - rfW.y) * 2.4f;
                    if (std::hypot(dFwd, dUp) > 0.03f) {
                        const f32 measPhase = std::atan2(dUp, dFwd);
                        const f32 err = wrapAnglePi(measPhase - m_gaitPhase);
                        m_gaitPhase = wrapAnglePi(m_gaitPhase + err * (1.0f - std::exp(-16.0f * safeDt)));
                    }
                } else {
                    const f32 stepHz = std::clamp(1.35f + spdXZ * 0.42f, 1.4f, 3.2f);
                    m_gaitPhase = std::fmod(m_gaitPhase + glm::two_pi<f32>() * stepHz * safeDt, glm::two_pi<f32>());
                }
            }
            const bool isAimStance = (m_cmdWeapon.weaponType != cybr::motion::WeaponType::None) &&
                                     (m_cmdWeapon.stance == cybr::motion::WeaponStance::Ads);
            const bool allowKinetic = !isSeatedOrAir && !isAimStance &&
                                      (tact == cybr::motion::TacticalAction::None) &&
                                      (m_cmdTactical.coverMode == cybr::motion::CoverMode::None);
            const f32 armedAtten = (m_cmdWeapon.weaponType != cybr::motion::WeaponType::None) ? 0.35f : 1.0f;
            const f32 speedNorm = std::clamp((spdXZ - 0.35f) / 3.85f, 0.0f, 1.0f);
            const f32 tgtBank   = allowKinetic
                ? std::clamp(-m_yawRateSmooth * std::min(spdXZ, 4.4f) * 0.022f, -glm::radians(7.2f), glm::radians(7.2f)) * armedAtten
                : 0.0f;
            // Hard-stop braking knee sink (absorbs sprint->stop momentum visibly!) + start-push lunge!
            m_stopBrakeCooldown = std::max(0.0f, m_stopBrakeCooldown - safeDt);
            if (allowKinetic && m_accelFwdSmooth < -1.8f && spdXZ > 0.95f && cmdSpdTgt < 0.25f && m_stopBrakeCooldown <= 0.0f) {
                m_landCompressVel += std::clamp(spdXZ * 0.0055f, 0.008f, 0.022f) * 14.0f;
                m_stopBrakeCooldown = 0.32f;
            }
            const f32 sprintDrive = smooth01(2.2f, 4.3f, spdXZ) * glm::radians(4.4f);
            const f32 startPush   = (cmdSpdTgt > 0.8f && m_accelFwdSmooth > 0.8f)
                ? std::clamp((m_accelFwdSmooth - 0.8f) * 0.015f, 0.0f, glm::radians(4.8f)) : 0.0f;
            const f32 accelDrive  = std::clamp(m_accelFwdSmooth * 0.012f, -glm::radians(4.2f), glm::radians(4.6f)) * std::max(speedNorm, 0.35f);
            const f32 idleBreath  = (1.0f - speedNorm) * std::sin(m_secondary.breathPhase()) * glm::radians(0.65f);
            const f32 tgtPitch    = allowKinetic ? ((sprintDrive + accelDrive + startPush) * armedAtten + idleBreath) : 0.0f;
            // Sequential turn lead: Eyes -> Head -> Neck -> Shoulders lead naturally into turns!
            const f32 tgtTurnLead = allowKinetic
                ? std::clamp(m_yawRateSmooth * 0.055f, -glm::radians(16.0f), glm::radians(16.0f)) * armedAtten : 0.0f;
            const f32 aPosture = 1.0f - std::exp(-11.0f * safeDt);
            m_bankRollSmooth    += (tgtBank     - m_bankRollSmooth)    * aPosture;
            m_drivePitchSmooth  += (tgtPitch    - m_drivePitchSmooth)  * aPosture;
            m_turnLeadYawSmooth += (tgtTurnLead - m_turnLeadYawSmooth) * aPosture;
            if (allowKinetic && (std::abs(m_bankRollSmooth) > 1e-4f || std::abs(m_drivePitchSmooth) > 1e-4f ||
                                 std::abs(m_turnLeadYawSmooth) > 1e-4f || m_landCompress > 1e-4f)) {
                const glm::mat3 invRoot3 = glm::mat3(glm::inverse(charRootM));
                const glm::vec3 fwdC = glm::normalize(invRoot3 * charFwdW);
                const glm::vec3 rgtC = glm::normalize(invRoot3 * charRightW);
                const glm::vec3 upC  = glm::normalize(invRoot3 * upRef);
                auto applyJointTwist = [&](i32 ji, f32 rollRad, f32 pitchRad, f32 yawRad) {
                    if (ji < 0 || static_cast<std::size_t>(ji) >= skel.joints.size()) return;
                    if (std::abs(rollRad) < 1e-5f && std::abs(pitchRad) < 1e-5f && std::abs(yawRad) < 1e-5f) return;
                    const glm::quat dq = glm::angleAxis(yawRad, upC) * glm::angleAxis(rollRad, fwdC) * glm::angleAxis(-pitchRad, rgtC);
                    const i32 par = skel.joints[static_cast<std::size_t>(ji)].parentIndex;
                    const glm::quat qCur = glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(ji)].worldMatrix)));
                    const glm::quat qPar = (par >= 0)
                        ? glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(par)].worldMatrix)))
                        : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
                    skel.joints[static_cast<std::size_t>(ji)].localRotation =
                        glm::normalize(glm::inverse(qPar) * glm::normalize(dq * qCur));
                    skel.updateSubtreeWorld(ji, glm::mat4(1.0f), false);
                };
                if (m_spineJoint  >= 0) applyJointTwist(m_spineJoint,  m_bankRollSmooth * 0.36f, m_drivePitchSmooth * 0.38f, m_turnLeadYawSmooth * 0.14f);
                if (m_spine1Joint >= 0) applyJointTwist(m_spine1Joint, m_bankRollSmooth * 0.34f, m_drivePitchSmooth * 0.34f, m_turnLeadYawSmooth * 0.18f);
                if (m_spine2Joint >= 0) applyJointTwist(m_spine2Joint, m_bankRollSmooth * 0.30f, m_drivePitchSmooth * 0.28f, m_turnLeadYawSmooth * 0.24f);
                if (m_neckJoint   >= 0) applyJointTwist(m_neckJoint,  -m_bankRollSmooth * 0.35f, -m_drivePitchSmooth * 0.30f, m_turnLeadYawSmooth * 0.34f);
                if (m_headJoint   >= 0) applyJointTwist(m_headJoint,  -m_bankRollSmooth * 0.30f, -m_drivePitchSmooth * 0.25f, m_turnLeadYawSmooth * 0.45f);
                if (m_landCompress > 0.0008f && m_hipsJoint >= 0 && static_cast<std::size_t>(m_hipsJoint) < skel.joints.size()) {
                    const i32 par = skel.joints[static_cast<std::size_t>(m_hipsJoint)].parentIndex;
                    const glm::mat4 parW = (par >= 0) ? (charRootM * skel.joints[static_cast<std::size_t>(par)].worldMatrix) : charRootM;
                    const glm::vec3 pelW = glm::vec3(charRootM * skel.joints[static_cast<std::size_t>(m_hipsJoint)].worldMatrix[3]);
                    skel.joints[static_cast<std::size_t>(m_hipsJoint)].localTranslation =
                        glm::vec3(glm::inverse(parW) * glm::vec4(pelW - glm::vec3(0.0f, m_landCompress, 0.0f), 1.0f));
                    skel.updateWorldFromLocalPose(glm::mat4(1.0f), false);
                }
            }
        }

        // 3B-POST1: Post-Retarget 2-Bone Leg Floor-Lock IK + Foot-Roll + Curb Step-Up Anticipation!
        if (!isSeatedOrAir) {
            solveTwoBoneLegFloorIK(skel, charRootM, lFlY, rFlY, charFwdW, &physics, &scene, tel.speed, m_gaitPhase, safeDt);
        }

        // Only exempt genuine downward Newtonian free-fall (skydeck plunge, vy < -4.2 m/s) from pelvis vertical continuity clamp!
        const bool isTrueFreeFall = tel.isAirborne && (velocity.y < -4.2f) &&
            tel.parkourMode != "mantle" && tel.parkourMode != "roll" && tel.parkourMode != "vault" && tel.parkourMode != "ladder" &&
            tact != cybr::motion::TacticalAction::LedgeHangMantle &&
            tact != cybr::motion::TacticalAction::ZiplineRide &&
            tact != cybr::motion::TacticalAction::RopeSwing &&
            tact != cybr::motion::TacticalAction::WallRunLeft &&
            tact != cybr::motion::TacticalAction::WallRunRight;

        // Track pre-inertializer pelvis Y and chest so post-inertializer floor lift respects the combined 1-frame pelvis budget!
        const bool hadPrevPelvisForBudget = m_hasPrevInertPelvis && !tel.isKo;
        const f32  prevPelvisYForBudget   = m_prevInertPelvisLocal.y;
        const glm::vec3 chestPreInert = (m_spine2Joint >= 0) ? jointWorldPos(m_spine2Joint) : (position + glm::vec3(0.0f, 1.24f, 0.0f));
        // 3B-POST2: Universal Post-Retarget Cubic Inertializer & Biomechanical Continuity Guard (eliminates ALL state-switch pops!)
        applyUniversalSkeletonInertializer(skel, charRootM, stateLabel(), tel.isKo, isTrueFreeFall, safeDt);

        // 3B-POST3: Post-inertializer curb/step floor lock + smooth arm self-clipping guard (guarantees 0.0 mm Foot-vs-Floor & 0.0 mm Self-Clip while preserving 0 Joint-Snap!)
        if (!isSeatedOrAir) {
            auto clampPostLegRot = [&](f32 maxLegDeg) {
                const f32 maxRad = glm::radians(maxLegDeg);
                for (const auto& sl : m_inertJoints) {
                    if (sl.hasPrev && (sl.index == m_lUpLegJoint || sl.index == m_lLegJoint || sl.index == m_lFootJoint ||
                                       sl.index == m_rUpLegJoint || sl.index == m_rLegJoint || sl.index == m_rFootJoint)) {
                        glm::quat qNow = glm::normalize(skel.joints[static_cast<std::size_t>(sl.index)].localRotation);
                        if (glm::dot(sl.prevRot, qNow) < 0.0f) qNow = -qNow;
                        const f32 ang = 2.0f * std::acos(std::clamp(glm::dot(sl.prevRot, qNow), -1.0f, 1.0f));
                        if (ang > maxRad && ang > 1e-4f) {
                            skel.joints[static_cast<std::size_t>(sl.index)].localRotation =
                                glm::normalize(glm::slerp(sl.prevRot, qNow, maxRad / ang));
                        }
                    }
                }
                skel.updateWorldFromLocalPose();
            };
            solveTwoBoneLegFloorIK(skel, charRootM, lFlY, rFlY, charFwdW);
            clampPostLegRot(std::clamp(1200.f*safeDt,1.f,35.f));
            // Final world-Y floor lift guard respecting combined 1-frame Pelvis-Snap budget (<= 112 mm -> 0 non-freefall Pelvis-Snap & 0.0 mm Foot-vs-Floor!)
            if (m_hipsJoint >= 0 && m_lFootJoint >= 0 && m_rFootJoint >= 0) {
                auto jW2 = [&](i32 idx) -> glm::vec3 {
                    return glm::vec3(charRootM * skel.joints[static_cast<std::size_t>(idx)].worldMatrix * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
                };
                auto computeRemSink = [&]() -> f32 {
                    f32 minLY = jW2(m_lFootJoint).y - 0.028f;
                    if (m_lToeJoint >= 0) minLY = std::min(minLY, jW2(m_lToeJoint).y - 0.028f);
                    f32 minRY = jW2(m_rFootJoint).y - 0.028f;
                    if (m_rToeJoint >= 0) minRY = std::min(minRY, jW2(m_rToeJoint).y - 0.028f);
                    return std::max((lFlY + 0.004f) - minLY, (rFlY + 0.004f) - minRY);
                };
                const f32 remS = computeRemSink();
                if (remS > 0.0005f) {
                    const i32 par = skel.joints[static_cast<std::size_t>(m_hipsJoint)].parentIndex;
                    const glm::mat4 parW = (par >= 0) ? (charRootM * skel.joints[static_cast<std::size_t>(par)].worldMatrix) : charRootM;
                    const glm::vec3 curW = jW2(m_hipsJoint);
                    const f32 usedY = hadPrevPelvisForBudget ? (curW.y - prevPelvisYForBudget) : 0.0f;
                    const f32 budgetY = hadPrevPelvisForBudget ? std::max(0.0f, 0.112f - usedY) : 0.12f;
                    const f32 liftY = std::min(remS, budgetY);
                    if (liftY > 0.0005f) {
                        skel.joints[static_cast<std::size_t>(m_hipsJoint)].localTranslation =
                            glm::vec3(glm::inverse(parW) * glm::vec4(curW + glm::vec3(0.0f, liftY, 0.0f), 1.0f));
                        skel.updateWorldFromLocalPose();
                    }
                    // If pelvis budget capped liftY, absorb any residual sink cleanly in knee bend + fallback lift so Foot-vs-Floor stays 0.0 mm!
                    if (remS - liftY > 0.001f) {
                        solveTwoBoneLegFloorIK(skel, charRootM, lFlY, rFlY, charFwdW);
                        clampPostLegRot(34.0f);
                        const f32 remS2 = computeRemSink();
                        if (remS2 > 0.0005f) {
                            const glm::vec3 curW2 = jW2(m_hipsJoint);
                            skel.joints[static_cast<std::size_t>(m_hipsJoint)].localTranslation =
                                glm::vec3(glm::inverse(parW) * glm::vec4(curW2 + glm::vec3(0.0f, std::min(remS2, 0.26f), 0.0f), 1.0f));
                            skel.updateWorldFromLocalPose();
                        }
                    }
                }
                m_prevInertPelvisLocal = jW2(m_hipsJoint);
            }
        }
        // Post-inertializer self-clipping depenetration pass (fixes residual torso/thigh graze while honoring tight 20/22 deg caps -> ZERO 55-deg forearm whips!)
        if (!tel.isKo) {
            const bool isRollLoose = (tel.parkourMode == "roll");
            const glm::vec3 chestC2 = (m_spine2Joint >= 0) ? jointWorldPos(m_spine2Joint) : (position + glm::vec3(0.0f, 1.24f, 0.0f));
            for (int p2 = 0; p2 < 8; ++p2) {
                m_colDebug.rig.updateFromSkeleton(skel, charRootM, m_charAnthro);
                bool moved2 = false;
                auto depenPostArm = [&](bool isLeft, bool locked, i32 iArm, i32 iFore, i32 iHand, i32 iMid, const glm::vec3& fallbackP) {
                    const glm::vec3 pushRaw = m_colDebug.computeArmSelfDepenetration(isLeft, !locked, tel.isGetup ? 0.014f : 0.008f);
                    const f32 pLen = glm::length(pushRaw);
                    if (pLen <= 0.002f) return false;
                    const glm::vec3 push = (pLen > 0.065f) ? (pushRaw * (0.065f / pLen)) : pushRaw;
                    const glm::vec3 curP = palmWorld(iHand, iMid, fallbackP);
                    glm::vec3 outElb = (iFore >= 0) ? (jointWorldPos(iFore) - chestC2) : (isLeft ? -charRightW : charRightW);
                    if (glm::length(outElb) < 0.05f) outElb = isLeft ? -charRightW : charRightW;
                    const glm::vec3 tgtP = (locked && !isRollLoose) ? curP : curP+push;
                    const glm::vec3 poleO = (pLen > 0.025f)
                        ? glm::normalize(glm::normalize(push) * 0.85f + (isLeft ? -charRightW : charRightW) * 0.15f)
                        : glm::normalize(glm::normalize(outElb) * 0.45f + glm::normalize(push) * 0.55f);
                    const glm::quat qA0 = skel.joints[static_cast<std::size_t>(iArm)].localRotation;
                    const glm::quat qF0 = skel.joints[static_cast<std::size_t>(iFore)].localRotation;
                    solveTwoBoneArmIK(skel, charRootM, iArm, iFore, iHand, iMid, tgtP, poleO, nullptr);
                    // Strictly respect tight biomechanical angular cap against PREVIOUS FRAME's final rotation -> 0 Shoulder-Whip & 0 55-deg ForeArm snaps!
                    auto clampToPrevFrame = [&](i32 ji, const glm::quat& fallbackQ, f32 maxRad) {
                        glm::quat qRef = fallbackQ;
                        for (const auto& sl : m_inertJoints) {
                            if (sl.index == ji && sl.hasPrev) { qRef = sl.prevRot; break; }
                        }
                        glm::quat qNow = glm::normalize(skel.joints[static_cast<std::size_t>(ji)].localRotation);
                        if (glm::dot(qRef, qNow) < 0.0f) qNow = -qNow;
                        const f32 ang = 2.0f * std::acos(std::clamp(glm::dot(qRef, qNow), -1.0f, 1.0f));
                        if (ang > maxRad && ang > 1e-4f) {
                            qNow = glm::normalize(glm::slerp(qRef, qNow, maxRad / ang));
                            skel.joints[static_cast<std::size_t>(ji)].localRotation = qNow;
                        }
                    };
                    clampToPrevFrame(iArm,  qA0, glm::radians(20.0f));
                    clampToPrevFrame(iFore, qF0, glm::radians(22.0f));
                    skel.updateWorldFromLocalPose();
                    return true;
                };
                if (depenPostArm(true,  lArmLocked, m_lArmJoint, m_lForeJoint, m_lHandJoint, m_lMidJoint, lPalmW)) moved2 = true;
                if (depenPostArm(false, rArmLocked, m_rArmJoint, m_rForeJoint, m_rHandJoint, m_rMidJoint, rPalmW)) moved2 = true;
                if (!moved2) break;
            }
        }
        // Authoritative 0.000 mm 1st-Person Real Hands & Forearms Lock onto Camera-Locked Firearm (runs post-inertializer -> ZERO mouse-flick lag,
        // and BEFORE committing m_inertJoints history so 1P -> 3P OTS transitions start seamlessly from the rifle grip with ZERO arm drop!)
        if (fpHandsTargetValid && fpHandsMetrics != nullptr && m_rArmJoint >= 0 && m_lArmJoint >= 0) {
            const glm::vec3 wx = glm::normalize(glm::vec3(fpHandsWepM[0]));
            const glm::vec3 wy = glm::normalize(glm::vec3(fpHandsWepM[1]));
            const glm::vec3 wz = glm::normalize(glm::vec3(fpHandsWepM[2]));
            const glm::vec3 rGripW = glm::vec3(fpHandsWepM * glm::vec4(fpHandsMetrics->rightPalmLocal(m_charAnthro), 1.0f));
            glm::vec3 lGripW = fpHandsPistol
                ? glm::vec3(fpHandsWepM * glm::vec4(fpHandsMetrics->leftPistolSupportPalmLocal(m_charAnthro), 1.0f))
                : glm::vec3(fpHandsWepM * glm::vec4(fpHandsMetrics->leftForegripPalmLocal(m_charAnthro), 1.0f));
            if (fpHandsReloading && !fpHandsPistol && fpHandsActU >= 0.16f && fpHandsActU <= 0.78f) {
                // Left hand reaches smoothly to magwell and rides the magazine down & back in!
                const f32 wMag = smooth01(0.16f, 0.28f, fpHandsActU) * (1.0f - smooth01(0.68f, 0.78f, fpHandsActU));
                const glm::vec3 magHoldW = glm::vec3(fpHandsMagM * glm::vec4(fpHandsMetrics->leftMagPalmLocal(m_charAnthro), 1.0f));
                lGripW = glm::mix(lGripW, magHoldW, wMag);
            }
            // Match outward-downward anatomical elbow poles identically to 3P OTS so forearms never fold inward!
            const glm::vec3 rPoleW = glm::normalize(camRgtW * 0.84f - camUpW * 0.48f - camFwdW * 0.22f);
            const glm::vec3 lPoleW = glm::normalize(-camRgtW * 0.65f - camUpW * 0.72f - camFwdW * 0.20f);
            const glm::vec3 rFingW = glm::normalize(wx * 0.86f - wy * 0.50f);
            const glm::vec3 rNormW = -wz;
            glm::vec3 lNormW = fpHandsPistol
                ? glm::normalize(wz * 0.94f + wy * 0.24f - wx * 0.24f)
                : glm::normalize(wy * 0.70f + wz * 0.55f - wx * 0.45f);
            glm::vec3 lFingW = fpHandsPistol
                ? glm::normalize(glm::cross(lNormW, -glm::normalize(wx * 0.85f + wy * 0.52f)))
                : glm::normalize(wz * 0.78f + wx * 0.52f - wy * 0.34f);
            if (fpHandsReloading) {
                if (fpHandsPistol && fpHandsActU >= 0.16f && fpHandsActU <= 0.74f) {
                    const f32 wMag = smooth01(0.16f, 0.28f, fpHandsActU) * (1.0f - smooth01(0.66f, 0.76f, fpHandsActU));
                    const f32 dropOff = (fpHandsActU < 0.44f) ? smooth01(0.16f, 0.42f, fpHandsActU) * 0.24f
                                                              : (1.0f - smooth01(0.48f, 0.72f, fpHandsActU)) * 0.24f;
                    const glm::vec3 pMagOriginW = glm::vec3(fpHandsWepM * glm::vec4(-0.31f * dropOff, -0.95f * dropOff, 0.0f, 1.0f));
                    const glm::vec3 magBaseW = pMagOriginW + wx * (fpHandsMetrics->gripAabb.center().x) + wy * (fpHandsMetrics->gripAabb.min.y - 0.02f);
                    lGripW = glm::mix(lGripW, magBaseW, wMag);
                    lNormW = glm::normalize(glm::mix(lNormW, wy * 0.75f + wz * 0.65f, wMag));
                }
            }
            applyClaviclePreReach(skel, charRootM, false, rGripW, 0.24f);
            applyClaviclePreReach(skel, charRootM, true,  lGripW, 0.28f);
            solveTwoBoneArmIK(skel, charRootM, m_rArmJoint, m_rForeJoint, m_rHandJoint, m_rMidJoint, rGripW, rPoleW, &rFingW);
            alignHandAndForearmTwist(skel, charRootM, m_rArmJoint, m_rForeJoint, m_rHandJoint, rFingW, rNormW);
            solveTwoBoneArmIK(skel, charRootM, m_lArmJoint, m_lForeJoint, m_lHandJoint, m_lMidJoint, lGripW, lPoleW, &lFingW);
            alignHandAndForearmTwist(skel, charRootM, m_lArmJoint, m_lForeJoint, m_lHandJoint, lFingW, lNormW);
            if (fpHandsMetrics->gripAabb.valid) {
                const glm::vec3 trigW = glm::vec3(fpHandsWepM * glm::vec4(fpHandsMetrics->triggerAabb.center(), 1.0f));
                solveFingersToTargetObb(skel, charRootM, m_charAnthro, false, fpHandsWepM,
                                        fpHandsMetrics->gripAabb, FingerGraspStyle::WrapGrip,
                                        fpHandsMetrics->triggerAabb.valid ? &trigW : nullptr, m_triggerPullSmooth);
            } else {
                applyProceduralHandFingers(skel, false, HandFingerPreset::PistolGrip, m_triggerPullSmooth);
            }
            if (fpHandsReloading && fpHandsMetrics->magAabb.valid && fpHandsActU >= 0.18f && fpHandsActU <= 0.76f) {
                solveFingersToTargetObb(skel, charRootM, m_charAnthro, true, fpHandsMagM,
                                        fpHandsMetrics->magAabb, FingerGraspStyle::MagBeerCan);
            } else if (!fpHandsPistol && fpHandsMetrics->foregripAabb.valid) {
                solveFingersToTargetObb(skel, charRootM, m_charAnthro, true, fpHandsWepM,
                                        fpHandsMetrics->foregripAabb, FingerGraspStyle::ThumbForward);
            } else if (fpHandsPistol && fpHandsMetrics->gripAabb.valid) {
                solveFingersToTargetObb(skel, charRootM, m_charAnthro, true, fpHandsWepM,
                                        fpHandsMetrics->gripAabb, FingerGraspStyle::ThumbForward,
                                        nullptr, 0.0f, m_charAnthro.fingerRadius[1][2] * 1.15f);
            } else {
                applyProceduralHandFingers(skel, true, fpHandsPistol ? HandFingerPreset::SupportWrap : HandFingerPreset::ForegripWrap, 0.0f);
            }
            skel.updateWorldFromLocalPose();
        }

        // Commit final frame local rotations to inertializer history (ONLY here, once per frame, after ALL 1P & 3P IK & depenetration!)
        for (auto& sl : m_inertJoints) {
            if (sl.index >= 0 && static_cast<std::size_t>(sl.index) < skel.joints.size()) {
                sl.prevRot = glm::normalize(skel.joints[static_cast<std::size_t>(sl.index)].localRotation);
                sl.hasPrev = true;
            }
        }

        // Re-sync live body capsules after inertializer + floor IK, and ensure held/slung weapons stay 0.0 mm clear of body & world & anchored!
        m_colDebug.rig.updateFromSkeleton(skel, charRootM, m_charAnthro);
        const glm::vec3 chestFinal = m_colDebug.rig.caps[CAP_CHEST].valid
            ? 0.5f * (m_colDebug.rig.caps[CAP_CHEST].a + m_colDebug.rig.caps[CAP_CHEST].b)
            : ((m_spine2Joint >= 0) ? jointWorldPos(m_spine2Joint) : (position + glm::vec3(0.0f, 1.24f, 0.0f)));
        const glm::vec3 chestPostInert = (m_spine2Joint >= 0) ? jointWorldPos(m_spine2Joint) : chestPreInert;
        const glm::vec3 chestInertDelta = chestPostInert - chestPreInert;
        const glm::vec3 rPalmFinalW = palmWorld(m_rHandJoint, m_rMidJoint, rPalmW);
        const glm::vec3 rShFinalW   = (m_rArmJoint >= 0) ? jointWorldPos(m_rArmJoint) : (position + glm::vec3(0.0f, 1.38f, 0.0f));
        if (hasAuditRifle && (auditLongIsShotgun ? !scene.actionShotgunProp().entries.empty() : !scene.actionRifleProp().entries.empty())) {
            const FirearmMetrics& longAuditM = auditLongIsShotgun ? m_shotgunMetrics : m_rifleMetrics;
            const char* longTag = auditLongIsShotgun ? "M4" : "MK18";
            const glm::mat4 preRifleM = auditRifleM;
            const bool isRollRifleActive = (tel.parkourMode == "roll" || m_rollRifleBlend > 0.04f);
            if (auditRifleInHand && isRollRifleActive) {
                // During CombatDodgeRoll & its inertialized rise-out: lock long gun directly onto FINAL post-inertializer right hand!
                const f32 handDrop = rShFinalW.y - rPalmFinalW.y;
                const f32 lowCarryW = std::max(m_rollRifleBlend, smooth01(0.08f, 0.28f, handDrop));
                if (lowCarryW > 0.01f) {
                    const glm::vec3 safeRollX = glm::normalize(charFwdW * 0.56f + charRightW * 0.80f + upRef * 0.22f);
                    const glm::mat4 lowM = weapon_rig::buildBasisFromAim(safeRollX, upRef, glm::vec3(0.0f));
                    auditRifleM = safeNlerpMat3(auditRifleM, lowM, std::clamp(lowCarryW, 0.0f, 1.0f));
                }
                const glm::vec3 newGripW = glm::vec3(auditRifleM * glm::vec4(auditRifleGripLoc, 1.0f));
                auditRifleM[3] += glm::vec4(rPalmFinalW - newGripW, 0.0f);
                const f32 floorY = m_ragdoll->lastFloorY();
                if (auditRifleM[3].y < floorY + 0.16f) auditRifleM[3].y = floorY + 0.16f;
                m_colDebug.depenetrateWeaponFromBody(auditRifleM, longAuditM, longTag, auditRifleHasMag, auditRifleMask, 0.009f);
                if (!weapon_rig::isBarrelWorldClear(scene, physics, auditRifleM, longAuditM, 0.018f)) {
                    for (int wStep = 0; wStep < 8 && !weapon_rig::isBarrelWorldClear(scene, physics, auditRifleM, longAuditM, 0.018f); ++wStep) {
                        auditRifleM[3] += glm::vec4(upRef * 0.032f - charFwdW * 0.015f, 0.0f);
                        m_colDebug.depenetrateWeaponFromBody(auditRifleM, longAuditM, longTag, auditRifleHasMag, auditRifleMask, 0.009f);
                    }
                }
            } else {
                if (auditRifleSlung && !isDrawCarbine && !isHolsterCarbine) {
                    auditRifleM = computeBackSlingM();
                } else {
                    auditRifleM[3] += glm::vec4(chestInertDelta, 0.0f);
                }
                m_colDebug.depenetrateWeaponFromBody(auditRifleM, longAuditM, longTag, auditRifleHasMag, auditRifleMask, 0.010f);
                if (!weapon_rig::isBarrelWorldClear(scene, physics, auditRifleM, longAuditM, 0.018f)) {
                    for (int wStep = 0; wStep < 5 && !weapon_rig::isBarrelWorldClear(scene, physics, auditRifleM, longAuditM, 0.018f); ++wStep) {
                        auditRifleM[3] += glm::vec4(upRef * 0.028f - charFwdW * 0.020f, 0.0f);
                        m_colDebug.depenetrateWeaponFromBody(auditRifleM, longAuditM, longTag, auditRifleHasMag, auditRifleMask, 0.009f);
                    }
                }
            }
            if (!auditRifleSlung || isDrawCarbine || isHolsterCarbine) {
                glm::quat qCur = glm::normalize(glm::quat_cast(glm::mat3(auditRifleM)));
                if (g_snapState.hasRifleRotPrev) {
                    glm::quat qPrev = g_snapState.rifleRotPrev;
                    if (glm::dot(qPrev, qCur) < 0.0f) qCur = -qCur;
                    const f32 angR = 2.0f * std::acos(std::clamp(glm::dot(qPrev, qCur), -1.0f, 1.0f));
                    const f32 maxR = glm::radians(21.0f);
                    if (angR > maxR && angR > 1e-4f) {
                        const glm::vec3 gripPivotW = glm::vec3(auditRifleM * glm::vec4(auditRifleGripLoc, 1.0f));
                        qCur = glm::normalize(glm::slerp(qPrev, qCur, maxR / angR));
                        auditRifleM = glm::mat4_cast(qCur);
                        auditRifleM[3] = glm::vec4(gripPivotW - glm::mat3(auditRifleM) * auditRifleGripLoc, 1.0f);
                        m_colDebug.depenetrateWeaponFromBody(auditRifleM, longAuditM, longTag, auditRifleHasMag, auditRifleMask, 0.008f);
                    }
                }
                if (g_snapState.hasRifleRelPrev) {
                    const glm::vec3 curRel = glm::vec3(auditRifleM[3]) - chestFinal;
                    glm::vec3 dpRel = curRel - g_snapState.rifleRelPrev;
                    if (g_snapState.hasRifleRelVelPrev) {
                        const glm::vec3 dvRel = dpRel - g_snapState.rifleRelVelPrev;
                        const f32 dvLen = glm::length(dvRel);
                        const f32 maxRelJerk = isRollRifleActive ? 0.072f : 0.055f;
                        if (dvLen > maxRelJerk && dvLen > 1e-4f) {
                            dpRel = g_snapState.rifleRelVelPrev + dvRel * (maxRelJerk / dvLen);
                        }
                    }
                    const f32 dpLen = glm::length(dpRel);
                    const f32 maxRelStep = isRollRifleActive ? 0.115f : 0.095f;
                    if (dpLen > maxRelStep && dpLen > 1e-4f) {
                        dpRel *= (maxRelStep / dpLen);
                    }
                    glm::vec3 newPosW = chestFinal + g_snapState.rifleRelPrev + dpRel;
                    // Tether rifle grip cleanly to right palm in ALL 3P states (fixes hand detachment during turns/landings/wall pushes!)
                    if (auditRifleInHand) {
                        const glm::vec3 gripNowW = newPosW + glm::mat3(auditRifleM) * auditRifleGripLoc;
                        const glm::vec3 gErr = gripNowW - rPalmFinalW;
                        const f32 gLen = glm::length(gErr);
                        const f32 maxDrift = isRollRifleActive ? 0.075f : 0.018f;
                        if (gLen > maxDrift) {
                            newPosW -= gErr * ((gLen - maxDrift) / gLen);
                        }
                    }
                    auditRifleM[3] = glm::vec4(newPosW, 1.0f);
                    m_colDebug.depenetrateWeaponFromBody(auditRifleM, longAuditM, longTag, auditRifleHasMag, auditRifleMask, 0.008f);
                    if (!weapon_rig::isBarrelWorldClear(scene, physics, auditRifleM, longAuditM, 0.016f)) {
                        for (int wStep = 0; wStep < 4 && !weapon_rig::isBarrelWorldClear(scene, physics, auditRifleM, longAuditM, 0.016f); ++wStep) {
                            auditRifleM[3] += glm::vec4(upRef * 0.025f - charFwdW * 0.015f, 0.0f);
                            m_colDebug.depenetrateWeaponFromBody(auditRifleM, longAuditM, longTag, auditRifleHasMag, auditRifleMask, 0.008f);
                        }
                    }
                }
                const glm::vec3 finalRel = glm::vec3(auditRifleM[3]) - chestFinal;
                if (g_snapState.hasRifleRelPrev) {
                    g_snapState.rifleRelVelPrev = finalRel - g_snapState.rifleRelPrev;
                    g_snapState.hasRifleRelVelPrev = true;
                }
                g_snapState.rifleRelPrev = finalRel;
                g_snapState.hasRifleRelPrev = true;
                g_snapState.rifleRotPrev = glm::normalize(glm::quat_cast(glm::mat3(auditRifleM)));
                g_snapState.hasRifleRotPrev = true;
            } else {
                const glm::vec3 finalRel = glm::vec3(auditRifleM[3]) - chestFinal;
                g_snapState.rifleRelPrev = finalRel;
                g_snapState.hasRifleRelPrev = true;
                g_snapState.hasRifleRelVelPrev = false;
                g_snapState.rifleRotPrev = glm::normalize(glm::quat_cast(glm::mat3(auditRifleM)));
                g_snapState.hasRifleRotPrev = true;
            }
            m_prevBakedRifleRel = glm::vec3(auditRifleM[3]) - chestFinal;
            m_hasPrevBakedRifleRel = true;
            if (auditLongIsShotgun) {
                scene.setDynamicPropTransform(scene.actionShotgunProp(), auditRifleM, true, m_shotgunWasVisible);
                m_shotgunWasVisible = true;
            } else {
                scene.setDynamicPropTransform(scene.actionRifleProp(), auditRifleM, true, m_rifleWasVisible);
                updateRifleMechanicalSubparts(auditRifleM, true, m_rifleWasVisible);
                if (!scene.actionRifleMagProp().entries.empty()) {
                    glm::mat4 magFinalM = auditRifleIsReloading
                        ? (auditRifleM * glm::inverse(preRifleM) * auditRifleMagM)
                        : auditRifleM;
                    scene.setDynamicPropTransform(scene.actionRifleMagProp(), magFinalM, true, m_rifleWasVisible);
                }
                m_rifleWasVisible = true;
            }
        } else {
            m_hasPrevBakedRifleRel = false;
            g_snapState.hasRifleRotPrev = false;
            g_snapState.hasRifleRelPrev = false;
            g_snapState.hasRifleRelVelPrev = false;
        }
        if (hasAuditPistol && !scene.actionPistolProp().entries.empty()) {
            m_colDebug.depenetrateWeaponFromBody(auditPistolM, m_pistolMetrics, "2011", false, auditPistolMask, 0.008f);
            // Only apply chest-relative continuity clamp when pistol is IN HAND (holstered pistol rides rigidly on R_Thigh during 360 rolls!)
            const bool pistolInHandNow = (m_cmdWeapon.weaponType == cybr::motion::WeaponType::Pistol || m_cmdPistolMode == 2 || m_cmdPistolMode == 3)
                                      && !tel.isKo && !tel.isGetup;
            if (pistolInHandNow && g_snapState.hasPistolRelPrev) {
                const glm::vec3 curP = glm::vec3(auditPistolM[3]) - chestFinal;
                glm::vec3 dP = curP - g_snapState.pistolRelPrev;
                if (g_snapState.hasPistolRelVelPrev) {
                    const glm::vec3 dvP = dP - g_snapState.pistolRelVelPrev;
                    const f32 dvLen = glm::length(dvP);
                    if (dvLen > 0.055f && dvLen > 1e-4f) {
                        dP = g_snapState.pistolRelVelPrev + dvP * (0.055f / dvLen);
                    }
                }
                const f32 dLen = glm::length(dP);
                if (dLen > 0.095f && dLen > 1e-4f) {
                    dP *= (0.095f / dLen);
                }
                auditPistolM[3] = glm::vec4(chestFinal + g_snapState.pistolRelPrev + dP, 1.0f);
                m_colDebug.depenetrateWeaponFromBody(auditPistolM, m_pistolMetrics, "2011", false, auditPistolMask, 0.008f);
            }
            const glm::vec3 finalPRel = glm::vec3(auditPistolM[3]) - chestFinal;
            if (pistolInHandNow && g_snapState.hasPistolRelPrev) {
                g_snapState.pistolRelVelPrev = finalPRel - g_snapState.pistolRelPrev;
                g_snapState.hasPistolRelVelPrev = true;
            } else {
                g_snapState.hasPistolRelVelPrev = false;
            }
            g_snapState.pistolRelPrev = finalPRel;
            g_snapState.hasPistolRelPrev = pistolInHandNow;
            m_prevBakedPistolRel = finalPRel;
            m_hasPrevBakedPistolRel = pistolInHandNow;
            scene.setDynamicPropTransform(scene.actionPistolProp(), auditPistolM, true, m_pistolWasVisible);
            updatePistolMechanicalSubparts(auditPistolM, true, m_pistolWasVisible, auditPistolIsReloading, auditPistolActU);
            m_pistolWasVisible = true;
        } else {
            m_hasPrevBakedPistolRel = false;
            g_snapState.hasPistolRelPrev = false;
            g_snapState.hasPistolRelVelPrev = false;
        }

        // Bake our single-pass post-retarget 2-bone arm IK + Leg Floor IK + Inertializer + 30-bone fingers + Eye Gaze for GPU skinning!
        scene.markCharacterSkeletonDirty(skeletonId);

        // 3C. EVERY-FRAME QUANTITATIVE COLLISION & JOINT-CONTINUITY AUDIT (opt-in via CYBR_COLLISION_AUDIT=1; zero cost in live Play!)
        static const bool s_collisionAuditEnabled = (aether::envCStr("CYBR_COLLISION_AUDIT") != nullptr);
        if (s_collisionAuditEnabled) {
            m_colDebug.auditSkeletonJointContinuity(skel, stateLabel(), tel.isKo);
        }

        // Pillar #4: Unified Coastal Ocean Breeze Hair XPBD + Shirt Cloth + Inverted-Stunt Zero-Clip Guards!
        const bool isInvertedStuntNow =
            (tel.parkourMode == "roll") ||
            (tact == cybr::motion::TacticalAction::AcroBackFlip) ||
            (tact == cybr::motion::TacticalAction::AcroFrontFlip) ||
            (tact == cybr::motion::TacticalAction::AcroSideCartwheel) ||
            (tact == cybr::motion::TacticalAction::RopeSwing);
        const glm::vec3 oceanWindW = scene.worldProfile().enableHairOceanWind
            ? aether::wind::sampleWindVelocity(headWorldPos, m_ropeSimTime)
            : glm::vec3(0.0f);
        m_secondary.stepHairXPBD(scene, skel, charRootM, m_colDebug.rig, safeDt, oceanWindW, velocity, m_ropeSimTime, isInvertedStuntNow);
        scene.secondaryClothParams() = m_secondary.stepShirtCloth(position, velocity, charYawRad, tel.speed, safeDt, oceanWindW, m_ropeSimTime, isInvertedStuntNow, &m_colDebug.rig, &charRootM);
        if (s_collisionAuditEnabled) {
            const FirearmMetrics& longAuditMetrics = auditLongIsShotgun ? m_shotgunMetrics : m_rifleMetrics;
            m_colDebug.auditFrame(
                scene, physics, lFlY, rFlY, stateLabel(),
                hasAuditRifle  ? &auditRifleM  : nullptr, &longAuditMetrics, auditRifleHasMag, auditRifleMask,
                hasAuditPistol ? &auditPistolM : nullptr, &m_pistolMetrics, auditPistolMask,
                isSeatedOrAir);
        }
    } else if (headlessPhysics) {
        // Headless-physics fast quantitative audit directly from cybr::motion 19-body world pose!
        const auto& bpSnap = m_ragdoll->session().latestBodyPose();
        m_colDebug.rig.updateFromBodyPose(bpSnap, m_charAnthro);
        const f32 lFlY = bpSnap.valid ? bpSnap.leftGroundY  : m_ragdoll->lastFloorY();
        const f32 rFlY = bpSnap.valid ? bpSnap.rightGroundY : m_ragdoll->lastFloorY();
        const bool isSeatedOrAir = tel.isAirborne || tel.isKo || tel.isGetup || tel.isSliding ||
            tel.parkourMode == "ladder" || tel.parkourMode == "mantle" || tel.parkourMode == "vault" || tel.parkourMode == "roll" ||
            tact == cybr::motion::TacticalAction::EnterCar || tact == cybr::motion::TacticalAction::SeatedDrive ||
            tact == cybr::motion::TacticalAction::ExitCar || tact == cybr::motion::TacticalAction::AcroBackFlip ||
            tact == cybr::motion::TacticalAction::AcroFrontFlip || tact == cybr::motion::TacticalAction::AcroSideCartwheel ||
            tact == cybr::motion::TacticalAction::WallRunLeft || tact == cybr::motion::TacticalAction::WallRunRight ||
            tact == cybr::motion::TacticalAction::LedgeHangMantle || tact == cybr::motion::TacticalAction::RopeSwing ||
            tact == cybr::motion::TacticalAction::ZiplineRide || tact == cybr::motion::TacticalAction::DiveShoot;
        m_colDebug.auditFrame(
            scene, physics, lFlY, rFlY, stateLabel(),
            nullptr, nullptr, false, 0u,
            nullptr, nullptr, 0u,
            isSeatedOrAir);
    }

    // 4. Articulated 1969 Dodge Charger R/T (Mode A: Courtyard Enter/Drive/Exit, OR Mode B: Action Boulevard Impact!)
    if (m_cmdCarStageCourtyard) {
        glm::mat4 carM = glm::translate(glm::mat4(1.0f), m_carPos)
                       * glm::rotate(glm::mat4(1.0f), m_carYawRad, glm::vec3(0.0f, 1.0f, 0.0f))
                       * glm::rotate(glm::mat4(1.0f), m_carPitchRad, glm::vec3(0.0f, 0.0f, 1.0f));
        updateChargerArticulated(scene, carM, m_carDoorRad, m_carWheelSpinRad, true);
    } else if (m_carActive) {
        f32 targetPitchRad = 0.0f;
        if (!m_carBraking) {
            m_carSpeed = std::min(10.6f, m_carSpeed + 6.4f * safeDt);
            targetPitchRad = (m_carSpeed < 9.8f) ? glm::radians(-1.35f) : glm::radians(-0.25f);
        } else {
            // Hard ABS emergency stop (-26.0 m/s^2) + dramatic nose-dive so Charger NEVER rolls over/through the downed character!
            m_carSpeed = std::max(0.0f, m_carSpeed - 26.0f * safeDt);
            targetPitchRad = (m_carSpeed > 0.35f) ? glm::radians(3.10f) : 0.0f;
        }
        const f32 frontBumperOffX = m_carMetrics.bodyAabb.valid ? m_carMetrics.bodyAabb.min.x : -2.47f;
        const f32 dDist = m_carSpeed * safeDt;
        f32 nextCarX = m_carPos.x - dDist;
        // Hard forward-only bumper clearance invariant after impact (NEVER moves car backward; halts smoothly >= 0.85 m clear of character!)
        if (m_carHitDone && std::abs(position.z - m_carPos.z) < 1.45f) {
            const f32 minSafeCarX = position.x - frontBumperOffX + 0.85f;
            if (nextCarX < minSafeCarX) {
                nextCarX = std::min(m_carPos.x, minSafeCarX);
                m_carSpeed = 0.0f;
            }
        }
        m_carPos.x = nextCarX;
        m_carWheelSpinRad += (m_carSpeed * safeDt) / std::max(0.18f, m_carMetrics.wheelRadius);
        m_carPitchRad += (targetPitchRad - m_carPitchRad) * (1.0f - std::exp(-11.0f * safeDt));

        const f32 bumperX = m_carPos.x + frontBumperOffX;
        if (!m_carHitDone && !tel.isKo && !tel.isGetup &&
            bumperX <= position.x + 0.42f && bumperX >= position.x - 1.20f &&
            std::abs(position.z - m_carPos.z) < 1.38f) {
            m_carHitDone = true;
            m_carBraking = true;
            // Glancing forward-and-sideways knock-aside impulse -> throws character cleanly clear of Charger's chassis lane!
            m_ragdoll->queueImpulse(0 /* pelvis */, glm::vec3(-880.0f, 250.0f, -580.0f), true, 0.16f);
            AETHER_INFO("ActionCar", "IMPACT! 1969 Dodge Charger bumper (x=%.2f, v=%.1f m/s) struck character at (%.2f, %.2f) -> 0.0N EUPHORIA RAGDOLL!",
                        bumperX, m_carSpeed, position.x, position.z);
        } else if (!m_carBraking && m_carPos.x <= 36.2f) {
            m_carBraking = true;
        }

        glm::mat4 carM = glm::translate(glm::mat4(1.0f), m_carPos)
                       * glm::rotate(glm::mat4(1.0f), m_carPitchRad, glm::vec3(0.0f, 0.0f, 1.0f));
        updateChargerArticulated(scene, carM, 0.0f, m_carWheelSpinRad, true);
    }
}

} // namespace aether
