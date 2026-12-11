#pragma once

#include "core/log.hpp"
#include "core/types.hpp"
#include "gameplay/character_controller.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace aether {

// Data-driven hot-reloadable choreography config shared 1:1 between
// --headless-physics (<1s physics runner) and live Vulkan --record-mp4 capture.
struct SandboxCourseConfig {
    bool useZeroRoot          = true;
    bool skipCircle           = false;
    f32  startX               = -3.0f;
    f32  startY               = 0.0f;
    f32  startZ               = 0.0f;
    f32  startYawDeg          = 90.0f;

    f32  idleHoldSec          = 0.25f;
    f32  sprintInZGain        = 0.55f;
    f32  sprintInZClamp       = 0.35f;
    f32  circleEntryX         = 0.45f;

    f32  circleCenterX        = 1.20f;
    f32  circleCenterZ        = -3.55f;
    f32  circleRadius         = 3.10f;
    f32  circleRadialGain     = 0.65f;
    f32  circleRadialClamp    = 0.52f;
    f32  circleExitMarginRad  = 0.34f;

    f32  lanePdKp             = 0.48f;
    f32  lanePdKd             = 0.36f;
    f32  lanePdClamp          = 0.45f;
    f32  prePortalStartX      = 9.60f;
    f32  prePortalEndX        = 13.80f;
    f32  prePortalTargetZ     = -0.42f;

    f32  hurdleTriggerX       = 5.95f;
    f32  hurdleMaxX           = 8.15f;

    f32  portalTriggerX       = 11.55f;
    f32  portalMaxX           = 13.25f;
    f32  portalMinSpeed       = 2.50f;

    f32  vaultTriggerX        = 17.45f;
    f32  vaultMaxX            = 19.25f;

    f32  rampEaseStartX       = 21.40f;
    f32  rampEaseEndX         = 24.20f;
    f32  rampEaseScale        = 0.72f;

    f32  deckLeapTriggerX     = 31.80f;
    f32  deckLeapMaxX         = 33.45f;

    f32  victorySlideTriggerX = 36.25f;
    f32  victorySlideMaxY     = 0.25f;

    f32  stopAfterSlideX      = 39.20f;
    f32  stopHardX            = 41.60f;

    f32  camInitYawDeg        = 58.0f;
    f32  camInitPitchRad      = -0.11f;
    f32  camSpringArmDist     = 3.25f;
    f32  camCircleOffsetDeg   = 28.0f;
    f32  camDefaultDeg        = 60.0f;
    f32  camPortalDeg         = 64.0f;
    f32  camVaultDeg          = 50.0f;
    f32  camRampDeg           = 58.0f;
    f32  camFinishDeg         = 54.0f;
    f32  camStopDeg           = 52.0f;

    // Optional data-driven Mega-Gauntlet arrays (when non-empty, drive unlimited back-to-back obstacles!)
    std::vector<f32> jumpTriggersX;      // X positions to fire athletic jump / Slide-Jump!
    std::vector<f32> slideTriggersX;     // X positions to fire high-speed low-duck portal clearance
    std::vector<f32> crouchZonesFlat;    // Flat pairs [x0, x1, ...] holding crouchHeld (downhill slope power-slide!)
    std::vector<f32> shoveTriggersX;     // X positions to trigger live physical shove catch-step!
    f32              koTriggerX          = 9999.0f; // Optional X position for Euphoria KO -> Floor-Push Get-Up climax
    f32              bhopAutoStartX      = 9999.0f; // Optional X position after which B-Hop chain jumps auto-fire on landing
    std::vector<f32> zWaypointsFlat;     // Flat pairs [x0, z0, x1, z1, ...] piecewise-linear lane spline
    std::vector<f32> easeZonesFlat;      // Flat triples [x0, x1, scale, ...] speed easing zones
    std::vector<f32> camZonesFlat;       // Flat triples [x0, x1, yawDeg, ...] camera framing zones
};

struct SandboxParkourState {
    int  phase           = 0; // 0=idle, 1=sprint-in, 2=circle-run, 3=obstacle-lane, 4=stop
    f32  circlePrevTheta = 0.0f;
    f32  circleAngleAcc  = 0.0f;
    bool circleInit      = false;
    bool hurdleJumped    = false;
    bool portalSlid      = false;
    bool vaultJumped     = false;
    bool deckLeaped      = false;
    bool victorySlid     = false;
    u32  stopStartFrame  = 0;

    // Mega-Gauntlet dynamic trigger tracking
    bool gauntletMode         = false;
    u32  nextJumpIdx          = 0;
    u32  nextSlideIdx         = 0;
    u32  nextShoveIdx         = 0;
    bool koTriggered          = false;
    bool prevCrouchZone       = false;
    u32  totalJumpTargets     = 0;
    u32  totalSlideTargets    = 0;
    u32  jumpsTriggered       = 0;
    u32  slidesTriggered      = 0;
    i32  maxBhopChain         = 0;
    f32  goalFinishX          = 40.0f;
    bool skipCircle           = false;

    // Objective run telemetry (identical in headless-physics & live Vulkan capture)
    f32  minBalance      = 1.0f;
    f32  maxSpeed        = 0.0f;
    f32  maxX            = -100.0f;
    f32  hurdlePeakHeadY = 0.0f;
    f32  portalMinHeadY  = 9.99f;
    f32  vaultPeakHeadY  = 0.0f;
    f32  rampMaxHeadY    = 0.0f;
    i32  maxFractures    = 0;
    u32  koFrames        = 0;
    u32  lowBalFrames    = 0;
    u32  circleDoneFrame = 0;
    u32  hurdleFrame     = 0;
    u32  portalFrame     = 0;
    u32  vaultFrame      = 0;
    u32  deckFrame       = 0;
    u32  victoryFrame    = 0;
};

inline std::string resolveSandboxCourseConfigPath(const std::string& explicitPath) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!explicitPath.empty()) {
        if (fs::exists(explicitPath, ec)) return explicitPath;
        return explicitPath;
    }
    if (fs::exists("assets/sandbox_course.json", ec)) {
        return "assets/sandbox_course.json";
    }
#ifdef AETHER_SHADER_DIR
    fs::path p = fs::path(AETHER_SHADER_DIR).parent_path() / "assets/sandbox_course.json";
    if (fs::exists(p, ec)) return p.string();
#endif
    return {};
}

// Zero-dependency flat JSON parser for SandboxCourseConfig (supports numbers, booleans, and // comments).
inline bool loadSandboxCourseConfig(const std::string& explicitPath, SandboxCourseConfig& cfg) {
    std::string path = resolveSandboxCourseConfigPath(explicitPath);
    if (path.empty()) return false;
    std::ifstream ifs(path);
    if (!ifs) {
        if (!explicitPath.empty()) {
            AETHER_WARN("CourseConfig", "Failed to open course config '%s' — using built-in golden defaults.", path.c_str());
        }
        return false;
    }

    // Strip optional // line comments
    std::string text;
    std::string line;
    while (std::getline(ifs, line)) {
        auto cpos = line.find("//");
        if (cpos != std::string::npos) line.resize(cpos);
        text += line;
        text.push_back('\n');
    }

    std::unordered_map<std::string, f64> numVals;
    std::unordered_map<std::string, std::vector<f32>> arrVals;
    std::size_t pos = 0;
    const std::size_t n = text.size();
    auto skipWs = [&]() {
        while (pos < n && (std::isspace(static_cast<unsigned char>(text[pos])) || text[pos] == ',' || text[pos] == '{' || text[pos] == '}')) {
            ++pos;
        }
    };
    while (pos < n) {
        skipWs();
        if (pos >= n) break;
        if (text[pos] != '"') { ++pos; continue; }
        ++pos;
        std::size_t kStart = pos;
        while (pos < n && text[pos] != '"') ++pos;
        std::string key = text.substr(kStart, pos - kStart);
        if (pos < n && text[pos] == '"') ++pos;
        while (pos < n && text[pos] != ':') ++pos;
        if (pos < n && text[pos] == ':') ++pos;
        while (pos < n && std::isspace(static_cast<unsigned char>(text[pos]))) ++pos;
        if (pos >= n) break;

        if (text[pos] == '[') {
            ++pos;
            std::vector<f32> flat;
            int depth = 1;
            while (pos < n && depth > 0) {
                char c = text[pos];
                if (c == '[') { ++depth; ++pos; }
                else if (c == ']') { --depth; ++pos; }
                else if (std::isdigit(static_cast<unsigned char>(c)) || c == '-' || c == '+' || c == '.') {
                    const char* sp = text.c_str() + pos;
                    char* ep = nullptr;
                    double v = std::strtod(sp, &ep);
                    if (ep > sp) {
                        flat.push_back(static_cast<f32>(v));
                        pos = static_cast<std::size_t>(ep - text.c_str());
                    } else {
                        ++pos;
                    }
                } else {
                    ++pos;
                }
            }
            arrVals[key] = std::move(flat);
        } else if (text.compare(pos, 4, "true") == 0) {
            numVals[key] = 1.0;
            pos += 4;
        } else if (text.compare(pos, 5, "false") == 0) {
            numVals[key] = 0.0;
            pos += 5;
        } else {
            const char* startPtr = text.c_str() + pos;
            char* endPtr = nullptr;
            double v = std::strtod(startPtr, &endPtr);
            if (endPtr > startPtr) {
                numVals[key] = v;
                pos = static_cast<std::size_t>(endPtr - text.c_str());
            } else {
                ++pos;
            }
        }
    }

    auto getF = [&](const char* k, f32& dst) {
        auto it = numVals.find(k);
        if (it != numVals.end() && std::isfinite(it->second)) dst = static_cast<f32>(it->second);
    };
    auto getB = [&](const char* k, bool& dst) {
        auto it = numVals.find(k);
        if (it != numVals.end()) dst = (it->second != 0.0);
    };
    auto getArr = [&](const char* k, std::vector<f32>& dst) {
        auto it = arrVals.find(k);
        if (it != arrVals.end()) dst = it->second;
    };

    getB("useZeroRoot",          cfg.useZeroRoot);
    getB("skipCircle",           cfg.skipCircle);
    getF("startX",               cfg.startX);
    getF("startY",               cfg.startY);
    getF("startZ",               cfg.startZ);
    getF("startYawDeg",          cfg.startYawDeg);
    getF("idleHoldSec",          cfg.idleHoldSec);
    getF("sprintInZGain",        cfg.sprintInZGain);
    getF("sprintInZClamp",       cfg.sprintInZClamp);
    getF("circleEntryX",         cfg.circleEntryX);
    getF("circleCenterX",        cfg.circleCenterX);
    getF("circleCenterZ",        cfg.circleCenterZ);
    getF("circleRadius",         cfg.circleRadius);
    getF("circleRadialGain",     cfg.circleRadialGain);
    getF("circleRadialClamp",    cfg.circleRadialClamp);
    getF("circleExitMarginRad",  cfg.circleExitMarginRad);
    getF("lanePdKp",             cfg.lanePdKp);
    getF("lanePdKd",             cfg.lanePdKd);
    getF("lanePdClamp",          cfg.lanePdClamp);
    getF("prePortalStartX",      cfg.prePortalStartX);
    getF("prePortalEndX",        cfg.prePortalEndX);
    getF("prePortalTargetZ",     cfg.prePortalTargetZ);
    getF("hurdleTriggerX",       cfg.hurdleTriggerX);
    getF("hurdleMaxX",           cfg.hurdleMaxX);
    getF("portalTriggerX",       cfg.portalTriggerX);
    getF("portalMaxX",           cfg.portalMaxX);
    getF("portalMinSpeed",       cfg.portalMinSpeed);
    getF("vaultTriggerX",        cfg.vaultTriggerX);
    getF("vaultMaxX",            cfg.vaultMaxX);
    getF("rampEaseStartX",       cfg.rampEaseStartX);
    getF("rampEaseEndX",         cfg.rampEaseEndX);
    getF("rampEaseScale",        cfg.rampEaseScale);
    getF("deckLeapTriggerX",     cfg.deckLeapTriggerX);
    getF("deckLeapMaxX",         cfg.deckLeapMaxX);
    getF("victorySlideTriggerX", cfg.victorySlideTriggerX);
    getF("victorySlideMaxY",     cfg.victorySlideMaxY);
    getF("stopAfterSlideX",      cfg.stopAfterSlideX);
    getF("stopHardX",            cfg.stopHardX);
    getF("camInitYawDeg",        cfg.camInitYawDeg);
    getF("camInitPitchRad",      cfg.camInitPitchRad);
    getF("camSpringArmDist",     cfg.camSpringArmDist);
    getF("camCircleOffsetDeg",   cfg.camCircleOffsetDeg);
    getF("camDefaultDeg",        cfg.camDefaultDeg);
    getF("camPortalDeg",         cfg.camPortalDeg);
    getF("camVaultDeg",          cfg.camVaultDeg);
    getF("camRampDeg",           cfg.camRampDeg);
    getF("camFinishDeg",         cfg.camFinishDeg);
    getF("camStopDeg",           cfg.camStopDeg);
    getArr("jumpTriggersX",      cfg.jumpTriggersX);
    getArr("slideTriggersX",     cfg.slideTriggersX);
    getArr("crouchZones",        cfg.crouchZonesFlat);
    getArr("shoveTriggersX",     cfg.shoveTriggersX);
    getF("koTriggerX",           cfg.koTriggerX);
    getF("bhopAutoStartX",       cfg.bhopAutoStartX);
    getArr("zWaypoints",         cfg.zWaypointsFlat);
    getArr("easeZones",          cfg.easeZonesFlat);
    getArr("camZones",           cfg.camZonesFlat);

    AETHER_INFO("CourseConfig", "Loaded %zu scalar + %zu array params from %s (zeroRoot=%s, skipCircle=%s, jumps=%zu, portals=%zu)",
                numVals.size(), arrVals.size(), path.c_str(), cfg.useZeroRoot ? "ON" : "OFF",
                cfg.skipCircle ? "YES" : "NO", cfg.jumpTriggersX.size(), cfg.slideTriggersX.size());
    return (!numVals.empty() || !arrVals.empty());
}

inline void stepSandboxCourse(
    const SandboxCourseConfig& cfg,
    SandboxParkourState& sbState,
    const PlayableCharacterController& charCtrl,
    CharacterInput& inp,
    u32 f,
    f32 t)
{
    auto aimCamYawRad = [&](f32 targetRad, f32 gain, f32 maxStepDeg) {
        f32 errRad = targetRad - charCtrl.camYawRad;
        while (errRad >  glm::pi<f32>()) errRad -= glm::two_pi<f32>();
        while (errRad < -glm::pi<f32>()) errRad += glm::two_pi<f32>();
        inp.lookDeltaYawDeg = -std::clamp(glm::degrees(errRad) * gain, -maxStepDeg, maxStepDeg);
    };
    auto steerWorldDir = [&](glm::vec3 desDir) {
        desDir.y = 0.0f;
        if (glm::length(desDir) < 1e-4f) return;
        desDir = glm::normalize(desDir);
        glm::vec3 camFlatFwd(std::sin(charCtrl.camYawRad), 0.0f, std::cos(charCtrl.camYawRad));
        glm::vec3 camFlatRight(-camFlatFwd.z, 0.0f, camFlatFwd.x);
        inp.moveForward = glm::dot(desDir, camFlatFwd);
        inp.moveRight   = glm::dot(desDir, camFlatRight);
    };

    const f32 px = charCtrl.position.x;
    const f32 pz = charCtrl.position.z;
    const auto telNow = charCtrl.ragdollTelemetry();
    if (!cfg.jumpTriggersX.empty() || !cfg.slideTriggersX.empty()) {
        sbState.gauntletMode      = true;
        sbState.totalJumpTargets  = static_cast<u32>(cfg.jumpTriggersX.size());
        sbState.totalSlideTargets = static_cast<u32>(cfg.slideTriggersX.size());
        sbState.goalFinishX       = cfg.stopHardX - 1.5f;
    }
    sbState.skipCircle = cfg.skipCircle;

    if (sbState.phase == 0) {
        aimCamYawRad(glm::radians(cfg.camInitYawDeg), 0.12f, 1.2f);
        if (t >= cfg.idleHoldSec) {
            sbState.phase = cfg.skipCircle ? 3 : 1;
            if (cfg.skipCircle) sbState.circleDoneFrame = f;
        }
    } else if (sbState.phase == 1) {
        glm::vec3 desDir = glm::normalize(glm::vec3(1.0f, 0.0f, std::clamp(-pz * cfg.sprintInZGain, -cfg.sprintInZClamp, cfg.sprintInZClamp)));
        steerWorldDir(desDir);
        inp.sprint = true;
        if (px >= cfg.rampEaseStartX && px <= cfg.rampEaseEndX) {
            inp.moveForward *= cfg.rampEaseScale;
            inp.moveRight   *= cfg.rampEaseScale;
        }
        aimCamYawRad(glm::radians(cfg.camInitYawDeg - 2.0f), 0.14f, 1.8f);
        if (px >= cfg.circleEntryX) {
            sbState.phase = 2;
            sbState.circleInit = false;
            sbState.circleAngleAcc = 0.0f;
        }
    } else if (sbState.phase == 2) {
        const f32 rx = px - cfg.circleCenterX;
        const f32 rz = pz - cfg.circleCenterZ;
        const f32 rDist = std::max(0.25f, std::hypot(rx, rz));
        const f32 theta = std::atan2(rx, rz);
        if (!sbState.circleInit) {
            sbState.circlePrevTheta = theta;
            sbState.circleInit = true;
        } else {
            f32 dTh = theta - sbState.circlePrevTheta;
            while (dTh >  glm::pi<f32>()) dTh -= glm::two_pi<f32>();
            while (dTh < -glm::pi<f32>()) dTh += glm::two_pi<f32>();
            sbState.circleAngleAcc += dTh;
            sbState.circlePrevTheta = theta;
        }
        glm::vec3 rHat(rx / rDist, 0.0f, rz / rDist);
        glm::vec3 tCcw(rz / rDist, 0.0f, -rx / rDist);
        f32 rErr = cfg.circleRadius - rDist;
        glm::vec3 desDir = glm::normalize(tCcw + rHat * std::clamp(rErr * cfg.circleRadialGain, -cfg.circleRadialClamp, cfg.circleRadialClamp));
        steerWorldDir(desDir);
        inp.sprint = true;
        if (px >= cfg.rampEaseStartX && px <= cfg.rampEaseEndX) {
            inp.moveForward *= cfg.rampEaseScale;
            inp.moveRight   *= cfg.rampEaseScale;
        }
        f32 desYaw = std::atan2(desDir.x, desDir.z);
        aimCamYawRad(desYaw - glm::radians(cfg.camCircleOffsetDeg), 0.16f, 3.8f);
        if (sbState.circleAngleAcc >= glm::two_pi<f32>() - cfg.circleExitMarginRad) {
            sbState.phase = 3;
            sbState.circleDoneFrame = f;
            AETHER_INFO("SandboxParkour", "f=%u (t=%.2fs): Completed 360-deg Circle Run (angle=%.1f deg), entering East Parkour Lane!",
                        f, t, glm::degrees(sbState.circleAngleAcc));
        }
    } else if (sbState.phase == 3) {
        // Update chase-camera yaw BEFORE projecting world steering into camera space
        // so camera framing angles NEVER perturb character steering physics!
        f32 camDeg = cfg.camDefaultDeg;
        if (!cfg.camZonesFlat.empty()) {
            for (std::size_t ci = 0; ci + 2 < cfg.camZonesFlat.size(); ci += 3) {
                if (px >= cfg.camZonesFlat[ci] && px <= cfg.camZonesFlat[ci + 1]) {
                    camDeg = cfg.camZonesFlat[ci + 2];
                    break;
                }
            }
        } else {
            if (px >= 10.6f && px <= 16.8f)      camDeg = cfg.camPortalDeg;
            else if (px >= 17.4f && px <= 22.0f) camDeg = cfg.camVaultDeg;
            else if (px >= 23.0f && px <= 29.0f) camDeg = cfg.camRampDeg;
            else if (px >= 31.2f && px <= 41.2f) camDeg = cfg.camFinishDeg;
        }
        aimCamYawRad(glm::radians(camDeg), 0.14f, 2.8f);

        // Piecewise-linear Z-waypoint spline for smooth banked S-curve slalom weaving!
        f32 zTarget = (px >= cfg.prePortalStartX && px <= cfg.prePortalEndX) ? cfg.prePortalTargetZ : 0.0f;
        if (cfg.zWaypointsFlat.size() >= 4) {
            const std::size_t nWp = cfg.zWaypointsFlat.size() / 2;
            const f32 xLook = px + 1.15f; // natural athletic lookahead into curves!
            if (xLook <= cfg.zWaypointsFlat[0]) {
                zTarget = cfg.zWaypointsFlat[1];
            } else if (xLook >= cfg.zWaypointsFlat[(nWp - 1) * 2]) {
                zTarget = cfg.zWaypointsFlat[(nWp - 1) * 2 + 1];
            } else {
                for (std::size_t wi = 0; wi + 1 < nWp; ++wi) {
                    const f32 x0 = cfg.zWaypointsFlat[wi * 2];
                    const f32 z0 = cfg.zWaypointsFlat[wi * 2 + 1];
                    const f32 x1 = cfg.zWaypointsFlat[(wi + 1) * 2];
                    const f32 z1 = cfg.zWaypointsFlat[(wi + 1) * 2 + 1];
                    if (xLook >= x0 && xLook <= x1) {
                        f32 u = (x1 > x0 + 1e-4f) ? std::clamp((xLook - x0) / (x1 - x0), 0.0f, 1.0f) : 0.0f;
                        // Smoothstep S-curve interpolation for natural banked slalom arcs
                        f32 su = u * u * (3.0f - 2.0f * u);
                        zTarget = z0 + (z1 - z0) * su;
                        break;
                    }
                }
            }
        }
        f32 zCorr = std::clamp((zTarget - pz) * cfg.lanePdKp - charCtrl.velocity.z * cfg.lanePdKd, -cfg.lanePdClamp, cfg.lanePdClamp);
        glm::vec3 desDir = glm::normalize(glm::vec3(1.0f, 0.0f, zCorr));
        steerWorldDir(desDir);
        inp.sprint = true;

        f32 easeScale = 1.0f;
        if (!cfg.easeZonesFlat.empty()) {
            for (std::size_t ei = 0; ei + 2 < cfg.easeZonesFlat.size(); ei += 3) {
                if (px >= cfg.easeZonesFlat[ei] && px <= cfg.easeZonesFlat[ei + 1]) {
                    easeScale = cfg.easeZonesFlat[ei + 2];
                    break;
                }
            }
        } else if (px >= cfg.rampEaseStartX && px <= cfg.rampEaseEndX) {
            easeScale = cfg.rampEaseScale;
        }
        if (easeScale < 0.999f) {
            inp.moveForward *= easeScale;
            inp.moveRight   *= easeScale;
        }

        const bool readyAct = telNow.parkourMode.empty() && !telNow.isKo && !telNow.isGetup;

        // V7 Downhill Slope Power-Slide crouch zones (hold crouchHeld across the 16-deg chute!)
        bool inCrouchZone = false;
        for (std::size_t ci = 0; ci + 1 < cfg.crouchZonesFlat.size(); ci += 2) {
            if (px >= cfg.crouchZonesFlat[ci] && px <= cfg.crouchZonesFlat[ci + 1]) {
                inCrouchZone = true;
                break;
            }
        }
        if (inCrouchZone) {
            inp.crouchHeld = true;
            if (!sbState.prevCrouchZone) inp.slidePressed = true;
        }
        sbState.prevCrouchZone = inCrouchZone;

        // V7 Live physical shove catch-step triggers!
        while (sbState.nextShoveIdx < cfg.shoveTriggersX.size() && px > cfg.shoveTriggersX[sbState.nextShoveIdx] + 1.5f) {
            ++sbState.nextShoveIdx;
        }
        if (sbState.nextShoveIdx < cfg.shoveTriggersX.size() && px >= cfg.shoveTriggersX[sbState.nextShoveIdx] && readyAct) {
            inp.shovePressed = true;
            AETHER_INFO("SandboxParkour", "f=%u (t=%.2fs) x=%.2f: Triggered LIVE SHOVE CATCH-STEP!", f, t, px);
            ++sbState.nextShoveIdx;
        }

        // V7 Optional Fortnite/Apex Bunny-Hop Auto-Chain after Slide-Jump!
        if (px >= cfg.bhopAutoStartX && px < cfg.stopHardX - 1.5f && !telNow.isKo && !telNow.isGetup && !inCrouchZone) {
            if (!telNow.isAirborne && !telNow.isSliding && telNow.speed > 2.5f) {
                inp.jumpPressed = true;
            }
        }

        // V7 Optional Euphoria KO -> Floor-Push Get-Up Climax!
        if (!sbState.koTriggered && px >= cfg.koTriggerX && !telNow.isKo && !telNow.isGetup) {
            inp.knockdownPressed = true;
            sbState.koTriggered = true;
            sbState.phase = 4;
            sbState.stopStartFrame = f;
            AETHER_INFO("SandboxParkour", "f=%u (t=%.2fs) x=%.2f: Triggered EUPHORIA KO RAGDOLL -> FLOOR-PUSH GET-UP!", f, t, px);
        }

        if (sbState.gauntletMode) {
            // Skip any missed past triggers cleanly and fire each upcoming jump / Slide-Jump / low-duck portal!
            while (sbState.nextJumpIdx < cfg.jumpTriggersX.size() && px > cfg.jumpTriggersX[sbState.nextJumpIdx] + 1.85f) {
                ++sbState.nextJumpIdx;
            }
            const bool canJumpHere = readyAct || telNow.isSliding; // allow Fortnite/Apex Slide-Jump cancel out of a slope slide!
            if (sbState.nextJumpIdx < cfg.jumpTriggersX.size() && px >= cfg.jumpTriggersX[sbState.nextJumpIdx] && canJumpHere) {
                inp.jumpPressed = true;
                inp.crouchHeld  = false;
                ++sbState.jumpsTriggered;
                if (sbState.jumpsTriggered == 1) { sbState.hurdleJumped = true; sbState.hurdleFrame = f; }
                if (sbState.jumpsTriggered == 2) { sbState.vaultJumped  = true; sbState.vaultFrame  = f; }
                AETHER_INFO("SandboxParkour", "f=%u (t=%.2fs) x=%.2f y=%.2f: Triggered GAUNTLET JUMP #%u/%u (sliding=%d)!",
                            f, t, px, charCtrl.position.y, sbState.nextJumpIdx + 1, sbState.totalJumpTargets, telNow.isSliding ? 1 : 0);
                ++sbState.nextJumpIdx;
            }
            while (sbState.nextSlideIdx < cfg.slideTriggersX.size() && px > cfg.slideTriggersX[sbState.nextSlideIdx] + 1.65f) {
                ++sbState.nextSlideIdx;
            }
            if (sbState.nextSlideIdx < cfg.slideTriggersX.size() && px >= cfg.slideTriggersX[sbState.nextSlideIdx] && readyAct && telNow.speed > cfg.portalMinSpeed) {
                inp.slidePressed = true;
                ++sbState.slidesTriggered;
                if (sbState.slidesTriggered == 1) { sbState.portalSlid = true; sbState.portalFrame = f; }
                AETHER_INFO("SandboxParkour", "f=%u (t=%.2fs) x=%.2f y=%.2f: Triggered GAUNTLET PORTAL DUCK #%u/%u!",
                            f, t, px, charCtrl.position.y, sbState.nextSlideIdx + 1, sbState.totalSlideTargets);
                ++sbState.nextSlideIdx;
            }
        } else {
            if (!sbState.hurdleJumped && px >= cfg.hurdleTriggerX && px < cfg.hurdleMaxX && readyAct) {
                inp.jumpPressed = true;
                sbState.hurdleJumped = true;
                sbState.hurdleFrame = f;
                AETHER_INFO("SandboxParkour", "f=%u (t=%.2fs) x=%.2f: Triggered V3 0N HURDLE JUMP!", f, t, px);
            }
            if (!sbState.portalSlid && px >= cfg.portalTriggerX && px < cfg.portalMaxX && readyAct && telNow.speed > cfg.portalMinSpeed) {
                inp.slidePressed = true;
                sbState.portalSlid = true;
                sbState.portalFrame = f;
                AETHER_INFO("SandboxParkour", "f=%u (t=%.2fs) x=%.2f: Triggered V3 0N OVERHEAD PORTAL SLIDE!", f, t, px);
            }
            if (!sbState.vaultJumped && px >= cfg.vaultTriggerX && px < cfg.vaultMaxX && readyAct) {
                inp.jumpPressed = true;
                sbState.vaultJumped = true;
                sbState.vaultFrame = f;
                AETHER_INFO("SandboxParkour", "f=%u (t=%.2fs) x=%.2f: Triggered V3 0N VAULT BOX JUMP!", f, t, px);
            }
            if (!sbState.deckLeaped && px >= cfg.deckLeapTriggerX && px < cfg.deckLeapMaxX && readyAct) {
                inp.jumpPressed = true;
                sbState.deckLeaped = true;
                sbState.deckFrame = f;
                AETHER_INFO("SandboxParkour", "f=%u (t=%.2fs) x=%.2f y=%.2f: Triggered V3 0N ELEVATED DECK LEAP!", f, t, px, charCtrl.position.y);
            }
            if (sbState.deckLeaped && !sbState.victorySlid && px >= cfg.victorySlideTriggerX && charCtrl.position.y < cfg.victorySlideMaxY && readyAct) {
                inp.slidePressed = true;
                sbState.victorySlid = true;
                sbState.victoryFrame = f;
                AETHER_INFO("SandboxParkour", "f=%u (t=%.2fs) x=%.2f: Triggered VICTORY FINISH SLIDE!", f, t, px);
            }
        }
        if ((sbState.victorySlid && px >= cfg.stopAfterSlideX) || px >= cfg.stopHardX) {
            sbState.phase = 4;
            sbState.stopStartFrame = f;
        }
    } else {
        aimCamYawRad(glm::radians(cfg.camStopDeg), 0.10f, 1.4f);
    }
}

inline void recordSandboxCourseMetrics(SandboxParkourState& st, const PlayableCharacterController& charCtrl) {
    const auto tel = charCtrl.ragdollTelemetry();
    const f32 px = charCtrl.position.x;
    const f32 hy = charCtrl.headWorldPos.y;
    st.minBalance   = std::min(st.minBalance, tel.balanceIntegrity);
    st.maxSpeed     = std::max(st.maxSpeed, tel.speed);
    st.maxX         = std::max(st.maxX, px);
    st.maxFractures = std::max(st.maxFractures, tel.fractureCount);
    st.maxBhopChain = std::max(st.maxBhopChain, tel.bhopChain);
    if (tel.isKo) ++st.koFrames;
    if (tel.balanceIntegrity < 0.70f) ++st.lowBalFrames;

    if (st.phase == 3) {
        if (px >= 6.8f && px <= 10.0f)  st.hurdlePeakHeadY = std::max(st.hurdlePeakHeadY, hy);
        if (px >= 12.2f && px <= 14.8f) st.portalMinHeadY  = std::min(st.portalMinHeadY, hy);
        if (px >= 18.0f && px <= 21.4f) st.vaultPeakHeadY  = std::max(st.vaultPeakHeadY, hy);
        if (px >= 23.6f && px <= 33.4f) st.rampMaxHeadY    = std::max(st.rampMaxHeadY, hy);
    }
}

inline void printSandboxCourseScorecard(const SandboxParkourState& st, u32 frames, f64 wallMs) {
    const f64 simSec = static_cast<f64>(frames) / 30.0;
    const f64 wallSec = std::max(1e-6, wallMs * 0.001);
    const f64 simFps = static_cast<f64>(frames) / wallSec;
    const f64 rtFactor = simSec / wallSec;
    const bool pass = st.gauntletMode
        ? (st.koFrames == 0 && st.maxFractures == 0 && st.jumpsTriggered == st.totalJumpTargets &&
           st.slidesTriggered == st.totalSlideTargets && st.maxX >= st.goalFinishX)
        : (st.koFrames == 0 && st.maxFractures == 0 && st.circleDoneFrame > 0 && st.hurdleJumped && st.portalSlid && st.vaultJumped);

    AETHER_INFO("CourseScorecard", "=================================================================");
    AETHER_INFO("CourseScorecard", "  SANDBOX COURSE SCORECARD [%s] | %u frames (%.2fs sim) in %.1f ms (%.0f sim FPS, %.1fx realtime)",
                pass ? "PASS" : "CHECK", frames, simSec, wallMs, simFps, rtFactor);
    if (st.gauntletMode) {
        AETHER_INFO("CourseScorecard", "  GAUNTLET: Jumps=%u/%u | Portals=%u/%u | MaxX=%.2fm (Goal=%.1fm) | MaxSpd=%.2f m/s | MaxBHop=x%d",
                    st.jumpsTriggered, st.totalJumpTargets, st.slidesTriggered, st.totalSlideTargets,
                    st.maxX, st.goalFinishX, st.maxSpeed, st.maxBhopChain);
    } else {
        AETHER_INFO("CourseScorecard", "  Circle 360: %.1f deg (done f=%u) | MaxX=%.2fm | MaxSpd=%.2f m/s",
                    glm::degrees(st.circleAngleAcc), st.circleDoneFrame, st.maxX, st.maxSpeed);
        AETHER_INFO("CourseScorecard", "  Hurdle: %s (f=%u, peakHeadY=%.2fm) | Portal: %s (f=%u, minHeadY=%.2fm)",
                    st.hurdleJumped ? "TRIG" : "MISS", st.hurdleFrame, st.hurdlePeakHeadY,
                    st.portalSlid ? "TRIG" : "MISS", st.portalFrame, (st.portalMinHeadY < 9.0f ? st.portalMinHeadY : 0.0f));
        AETHER_INFO("CourseScorecard", "  Vault:  %s (f=%u, peakHeadY=%.2fm) | RampMaxHeadY=%.2fm | DeckLeap=%s (f=%u) | VicSlide=%s (f=%u)",
                    st.vaultJumped ? "TRIG" : "MISS", st.vaultFrame, st.vaultPeakHeadY,
                    st.rampMaxHeadY, st.deckLeaped ? "TRIG" : "MISS", st.deckFrame,
                    st.victorySlid ? "TRIG" : "MISS", st.victoryFrame);
    }
    AETHER_INFO("CourseScorecard", "  Integrity: minBal=%.0f%% | lowBalFrames=%u | koFrames=%u | fractures=%d",
                st.minBalance * 100.0f, st.lowBalFrames, st.koFrames, st.maxFractures);
    AETHER_INFO("CourseScorecard", "=================================================================");
}

} // namespace aether
