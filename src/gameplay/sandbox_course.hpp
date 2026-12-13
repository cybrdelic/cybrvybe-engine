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
    bool actionDemo           = false; // Full Action Mega-Showcase: Circle Run + 3D MK18 Gunfight + Wall Mantle & Ladder Climb + Lotus Seven Vault + Live Moving Charger Impact!
    bool tacticalDemo         = false; // Tactical & Open-World Showcase: Terminal Tap, Loot Pickup, 360 Inspect, 2011 Pistol + MK18 Draw/ADS/Reload, Crouch-Walk Shoot, Low/High Cover Hide+Peek, Dodge Roll, Melee Crate Smash, Articulated Charger Enter/Drive/Exit!
    bool ultimateMegaDemo     = false; // Unbroken 6-Act Ultimate Mega Showcase: Emotes, 360 Flips, Tactical/Weapons/Cover/Dive-Shoot, Boxing/Spin-Kick/Crate-Smash, Charger Drive, Ladder/Seven Vault, Wall-Run/2-Stage Ledge Mantle/Zipline/Pendulum Rope Swing, Moving Charger 0.0N Ragdoll + Victory Finale!
    bool verticalSliceDemo    = false; // Focused 10s Vertical Slice: Sprint -> Zero-Pinning MuJoCo BackFlip -> CC0 pk_roll Roll -> CC0 Crouch-Walk Shoot!
    bool kinoCamera           = false; // CinemaScope anamorphic KINO cinematography: dynamic sweeping hero camera, f/2.0 autofocus bokeh, dramatic golden-hour rim light & wet tarmac reflections!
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

    // Action Mega-Showcase telemetry & state machine
    bool actionDemoMode       = false;
    int  actionStage          = 0;
    f32  actionStageStartT    = 0.0f;
    i32  maxShotsFired        = 0;
    f32  maxClimbY            = 0.0f;
    bool mantleReached        = false;
    bool ladderReached        = false;
    bool rollReached          = false;
    bool carVaultCleared      = false;
    bool carImpactDone        = false;
    bool getupCompleted       = false;
    u32  actionDoneFrame      = 0;

    // Tactical Open-World Showcase telemetry
    bool tacticalDemoMode     = false;
    bool tactTerminalDone     = false;
    bool tactLootDone         = false;
    bool tactInspectDone      = false;
    bool tactReloadDone       = false;
    bool tactCrouchShootDone  = false;
    bool tactCoverDone        = false;
    bool tactHighPeekDone     = false;
    bool tactMeleeDone        = false;
    bool tactCarEntered       = false;
    bool tactCarDriven        = false;
    bool tactCarExited        = false;
    f32  tactCarDriveDistM    = 0.0f;
    f32  tactCrouchMinHeadY   = 9.99f;
    f32  tactCoverMinHeadY    = 9.99f;

    // Ultimate Mega Showcase telemetry (ALL 6 Acts!) + Live CollisionDebugger Snapshot
    bool ultimateMegaMode     = false;
    bool megaEmotesDone       = false;
    bool megaFlipsDone        = false;
    bool megaDiveShootDone    = false;
    bool megaBoxingDone       = false;
    bool megaSpinKickDone     = false;
    bool megaWallRunDone      = false;
    bool megaLedgeHangDone    = false;
    bool megaZiplineDone      = false;
    bool megaRopeSwingDone    = false;
    bool megaFinaleDone       = false;
    bool megaTransitSlideDone = false;
    bool chargerKoObserved    = false;
    CollisionDebugger colSnapshot{};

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
    getB("actionDemo",           cfg.actionDemo);
    getB("tacticalDemo",         cfg.tacticalDemo);
    getB("ultimateMegaDemo",     cfg.ultimateMegaDemo);
    getB("verticalSliceDemo",    cfg.verticalSliceDemo);
    getB("kinoCamera",           cfg.kinoCamera);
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
    const f32 py = charCtrl.position.y;
    const f32 pz = charCtrl.position.z;
    const auto telNow = charCtrl.ragdollTelemetry();
    if (cfg.verticalSliceDemo) {
        sbState.skipCircle = true;
        if (cfg.kinoCamera) {
            // KINO CONTINUOUS ONER (35mm Anamorphic 2.35:1): sweeping hero low-angle with full head-to-toe headroom!
            if (t < 2.20f) {
                aimCamYawRad(glm::radians(-152.0f), 0.10f, 0.85f);
                inp.camZoomBias = +0.20f;
            } else if (t < 4.05f) {
                aimCamYawRad(glm::radians(-176.0f), 0.09f, 0.90f);
                inp.camZoomBias = +0.45f;
            } else if (t < 5.70f) {
                aimCamYawRad(glm::radians(-144.0f), 0.10f, 0.90f);
                inp.camZoomBias = +0.05f;
            } else {
                aimCamYawRad(glm::radians(-130.0f), 0.09f, 0.80f);
                inp.camZoomBias = -0.10f;
            }
        } else {
            // Wide side-3/4 tracking camera framed cleanly head-to-toe over unobstructed South Boulevard (z = 13.0)!
            aimCamYawRad(glm::radians(-146.0f), 0.14f, 1.5f);
            inp.camZoomBias = +0.55f;
        }
        const f32 laneZ = cfg.startZ;
        if (t < 2.15f) {
            // 0.00-2.15s: Crisp Athletic Sprint East!
            steerWorldDir(glm::vec3(1.0f, 0.0f, std::clamp((laneZ - pz) * 0.4f, -0.2f, 0.2f)));
            inp.sprint = true;
        } else if (t < 2.40f) {
            // 2.15-2.40s: Quick athletic brake plant!
        } else if (t < 3.90f) {
            // 2.40-3.90s: TRUE ZERO-PINNING MUJOCO BALLISTIC 360 BACK-FLIP!
            inp.tacticalAction = cybr::motion::TacticalAction::AcroBackFlip;
            inp.actionPhase01  = std::clamp((t - 2.40f) / 1.50f, 0.0f, 1.0f);
        } else if (t < 4.70f) {
            // 3.90-4.70s: Explosive sprint-out into Shoulder Roll!
            steerWorldDir(glm::vec3(1.0f, 0.0f, std::clamp((laneZ - pz) * 0.4f, -0.2f, 0.2f)));
            inp.sprint = true;
        } else if (t < 4.90f) {
            // 4.70-4.90s: Trigger REAL CC0 pk_roll Shoulder Parkour Roll!
            steerWorldDir(glm::vec3(1.0f, 0.0f, 0.0f));
            inp.tacticalAction = cybr::motion::TacticalAction::CombatDodgeRoll;
        } else if (t < 5.72f) {
            // 4.90-5.72s: Roll finishes cleanly (5.66s) and flows straight into low tactical crouch drop!
            steerWorldDir(glm::vec3(1.0f, 0.0f, 0.0f));
            if (t >= 5.68f) {
                inp.weaponType = 1;
                inp.crouchHeld = true;
            }
        } else {
            // 5.72-10.00s: TRUE LOW TACTICAL CROUCH-WALK SHOOTING EAST!
            inp.weaponType        = 1;
            inp.weaponAds         = true;
            inp.crouchHeld        = true;
            inp.strafeLock        = true;
            inp.hasAimYawOverride = true;
            inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.moveForward       = 1.0f;
            inp.moveRight         = std::clamp((laneZ - pz) * 0.5f, -0.25f, 0.25f);
            inp.weaponFire        = (t >= 6.10f) && (std::fmod(t - 6.10f, 1.05f) < 0.48f);
        }
        return;
    }
    if (cfg.ultimateMegaDemo) {
        sbState.ultimateMegaMode = true;
        sbState.skipCircle       = true;
        inp.consoleActivated     = sbState.tactTerminalDone;

        auto steerTo = [&](f32 tx, f32 tz, bool doSprint, f32 slowDist = 0.75f) -> f32 {
            glm::vec3 delta(tx - px, 0.0f, tz - pz);
            f32 dist = glm::length(delta);
            if (dist > 0.06f) {
                steerWorldDir(delta / dist);
                inp.sprint = doSprint && (dist > std::max(0.85f, slowDist));
                if (slowDist > 0.05f && dist < slowDist) {
                    f32 sc = std::clamp(dist / slowDist, 0.25f, 1.0f);
                    inp.moveForward *= sc;
                    inp.moveRight   *= sc;
                }
            }
            return dist;
        };
        auto nextMegaStage = [&](int nextStage, const char* msg) {
            sbState.actionStage       = nextStage;
            sbState.actionStageStartT = t;
            AETHER_INFO("UltimateMega", "f=%u (t=%.2fs) pos=(%.2f,%.2f,%.2f): -> Stage %d (%s)",
                        f, t, px, py, pz, nextStage, msg);
        };
        const f32 stT = t - sbState.actionStageStartT;
        const int stg = sbState.actionStage;

        // Staging control: Courtyard Charger active through Act 4 (Stages 0..28); Auto-Parkour enabled ONLY during Act 5 (Stages 29..32)!
        inp.carStageCourtyard   = (stg <= 28);
        inp.suppressAutoParkour = !(stg >= 29 && stg <= 32);
        // Persistent tactical gear loadout:
        // MK18 visible on back sling from Act 2 start through Act 3 sprint (stg 7..20, NEVER blinking out right after HolsterCarbine!)
        inp.showBackSlingRifle = (stg >= 7 && stg <= 20);
        inp.pistolMode         = (stg < 10) ? 1u : ((stg >= 13 && stg <= 20) ? 4u : ((stg >= 10 && stg < 13) ? 2u : 0u));

        // ===================== ACT 1: EMOTES & NEWTONIAN g=9.81 360 ACROBATICS =====================
        if (stg == 0) {
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.camZoomBias = +0.10f;
            aimCamYawRad(glm::radians(-132.0f), 0.12f, 1.5f);
            if (stT >= 0.45f) nextMegaStage(1, "ACT 1: EmoteWave");
        } else if (stg == 1) {
            const f32 dur = 1.45f;
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::EmoteWave;
            inp.actionPhase01  = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.camZoomBias    = +0.10f;
            aimCamYawRad(glm::radians(-130.0f), 0.12f, 1.5f);
            if (stT >= dur) nextMegaStage(2, "ACT 1: EmoteSalute");
        } else if (stg == 2) {
            const f32 dur = 1.40f;
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::EmoteSalute;
            inp.actionPhase01  = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.camZoomBias    = +0.10f;
            aimCamYawRad(glm::radians(-126.0f), 0.12f, 1.5f);
            if (stT >= dur) nextMegaStage(3, "ACT 1: EmoteDanceGroove");
        } else if (stg == 3) {
            const f32 dur = 1.95f;
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::EmoteDanceGroove;
            inp.actionPhase01  = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.camZoomBias    = +0.15f;
            aimCamYawRad(glm::radians(-136.0f), 0.12f, 1.5f);
            if (stT >= dur) nextMegaStage(4, "ACT 1: EmoteTauntBringIt");
        } else if (stg == 4) {
            const f32 dur = 1.50f;
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::EmoteTauntBringIt;
            inp.actionPhase01  = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.camZoomBias    = +0.10f;
            aimCamYawRad(glm::radians(-132.0f), 0.12f, 1.5f);
            if (stT >= dur) { sbState.megaEmotesDone = true; nextMegaStage(5, "ACT 1: Newtonian g=9.81 360 Back-Flip"); }
        } else if (stg == 5) {
            const f32 dur = 1.35f;
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::AcroBackFlip;
            inp.actionPhase01  = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.camZoomBias    = +0.35f;
            aimCamYawRad(glm::radians(-156.0f), 0.12f, 1.5f);
            if (stT >= dur) nextMegaStage(6, "ACT 1: Newtonian g=9.81 Tucked 360 Side-Flip");
        } else if (stg == 6) {
            const f32 dur = 1.32f;
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::AcroSideCartwheel;
            inp.actionPhase01  = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.camZoomBias    = +0.35f;
            aimCamYawRad(glm::radians(-126.0f), 0.12f, 1.5f);
            if (stT >= dur) { sbState.megaFlipsDone = true; nextMegaStage(7, "ACT 2: Approach Cyber Security Terminal"); }

        // ===================== ACT 2: TACTICAL INTERACT, FIREARMS, RELOAD, COVER & DIVE-SHOOT =====================
        } else if (stg == 7) {
            f32 dist = steerTo(-6.50f, 5.40f, false, 0.65f);
            aimCamYawRad(glm::radians(-144.0f), 0.12f, 1.5f);
            inp.camZoomBias = +0.10f;
            if (dist < 0.26f || stT > 1.90f) nextMegaStage(8, "ACT 2: Cyber Terminal 6-DOF Palm Tap");
        } else if (stg == 8) {
            const f32 dur = 1.55f;
            const f32 u = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(-90.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::TerminalInteract;
            inp.actionPhase01  = u;
            inp.hasInteractTarget = true; inp.interactTargetW = glm::vec3(-7.16f, 1.24f, 5.40f);
            inp.camZoomBias = -0.10f;
            aimCamYawRad(glm::radians(-144.0f), 0.12f, 1.5f);
            if (u >= 0.46f) { sbState.tactTerminalDone = true; inp.consoleActivated = true; }
            if (stT >= dur) nextMegaStage(9, "ACT 2: Approach Loot Crate");
        } else if (stg == 9) {
            f32 dist = steerTo(-5.30f, 5.40f, false, 0.35f);
            inp.camZoomBias = +0.10f;
            aimCamYawRad(glm::radians(-146.0f), 0.12f, 1.5f);
            if (dist < 0.10f || stT > 1.75f) nextMegaStage(10, "ACT 2: Squat Loot Pickup (CYBR-2011)");
        } else if (stg == 10) {
            const f32 dur = 1.85f;
            const f32 u = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::LootPickup;
            inp.actionPhase01  = u;
            inp.hasInteractTarget = true; inp.interactTargetW = glm::vec3(-4.96f, 0.58f, 5.40f);
            inp.pistolMode = (u < 0.38f) ? 1u : 2u;
            inp.camZoomBias = +0.15f;
            aimCamYawRad(glm::radians(-146.0f), 0.12f, 1.5f);
            if (u >= 0.50f) sbState.tactLootDone = true;
            if (stT >= dur) nextMegaStage(11, "ACT 2: 360 Close-Up Inspect (CYBR-2011)");
        } else if (stg == 11) {
            const f32 dur = 1.85f;
            const f32 u = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::InspectItem;
            inp.actionPhase01  = u;
            inp.pistolMode = 3u;
            inp.camZoomBias = 0.0f;
            aimCamYawRad(glm::radians(-124.0f), 0.12f, 1.5f);
            if (u >= 0.55f) sbState.tactInspectDone = true;
            if (stT >= dur) nextMegaStage(12, "ACT 2: CYBR-2011 ADS Burst -> Thigh Holster");
        } else if (stg == 12) {
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
            if (stT < 1.75f) {
                inp.weaponType = 3; inp.weaponAds = true;
                inp.weaponFire = (stT >= 0.35f && stT <= 0.78f) || (stT >= 1.15f && stT <= 1.50f);
                inp.pistolMode = 2u; inp.camZoomBias = +0.10f;
                aimCamYawRad(glm::radians(-122.0f), 0.12f, 1.5f);
            } else {
                const f32 hu = std::clamp((stT - 1.75f) / 0.85f, 0.0f, 1.0f);
                inp.tacticalAction = cybr::motion::TacticalAction::HolsterPistol;
                inp.actionPhase01  = hu;
                inp.pistolMode     = (hu < 0.94f) ? 2u : 4u;
                inp.camZoomBias    = +0.15f;
                aimCamYawRad(glm::radians(-128.0f), 0.12f, 1.5f);
            }
            if (stT >= 2.65f) nextMegaStage(13, "ACT 2: Unsling CYBR-MK18 Carbine");
        } else if (stg == 13) {
            const f32 dur = 1.25f;
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::DrawCarbine;
            inp.actionPhase01  = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.camZoomBias    = +0.10f;
            aimCamYawRad(glm::radians(-126.0f), 0.12f, 1.5f);
            if (stT >= dur) nextMegaStage(14, "ACT 2: MK18 Standing ADS Burst Fire");
        } else if (stg == 14) {
            inp.weaponType = 1; inp.weaponAds = true;
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.weaponFire = (stT >= 0.30f && stT <= 0.85f) || (stT >= 1.35f && stT <= 1.90f);
            inp.camZoomBias = +0.10f;
            aimCamYawRad(glm::radians(stT < 1.10f ? -120.0f : -132.0f), 0.12f, 1.5f);
            if (stT >= 1.90f) nextMegaStage(15, "ACT 2: Detached 3D PMAG Tactical Reload");
        } else if (stg == 15) {
            const f32 dur = 2.15f;
            const f32 u = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.weaponType = 1; inp.weaponAds = true;
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::ReloadWeapon;
            inp.actionPhase01  = u;
            inp.camZoomBias = +0.10f;
            aimCamYawRad(glm::radians(-126.0f), 0.12f, 1.5f);
            if (u >= 0.65f) sbState.tactReloadDone = true;
            if (stT >= dur) nextMegaStage(16, "ACT 2: Tactical Crouch-Walk Shooting to Low Cover");
        } else if (stg == 16) {
            if (px < -2.35f && stT < 3.10f) {
                if (px < -3.85f) steerTo(-3.65f, 6.35f, false, 0.0f);
                else             steerTo(-2.10f, 5.40f, false, 0.0f);
                inp.weaponType = 1; inp.weaponAds = true;
                inp.camZoomBias = +0.35f;
                aimCamYawRad(glm::radians(-132.0f), 0.12f, 1.5f);
                return;
            }
            inp.weaponType = 1; inp.weaponAds = true; inp.crouchHeld = true;
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.camZoomBias = +0.60f;
            sbState.tactCrouchMinHeadY = std::min(sbState.tactCrouchMinHeadY, charCtrl.headWorldPos.y);
            if (px < 2.80f && stT < 6.40f) {
                inp.moveForward = 1.0f;
                inp.moveRight   = std::clamp((5.40f - pz) * 0.9f, -0.4f, 0.4f);
                inp.weaponFire  = (std::fmod(stT, 0.95f) < 0.50f);
                aimCamYawRad(glm::radians(px < 0.5f ? -136.0f : -144.0f), 0.12f, 1.5f);
                if (px > 0.5f) sbState.tactCrouchShootDone = true;
            } else {
                steerTo(4.30f, 5.40f, false, 0.45f);
                inp.strafeLock = false; inp.hasAimYawOverride = false;
                aimCamYawRad(glm::radians(-148.0f), 0.12f, 1.5f);
                if (std::hypot(px - 4.30f, pz - 5.40f) < 0.28f || stT > 8.20f) {
                    sbState.tactCrouchShootDone = true;
                    nextMegaStage(17, "ACT 2: Low Cover Hide -> Pop-Up Peek & Fire");
                }
            }
        } else if (stg == 17) {
            inp.weaponType = 1; inp.weaponAds = true;
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.camZoomBias = +0.25f;
            if (stT < 1.30f) {
                inp.coverMode = cybr::motion::CoverMode::LowHide;
                sbState.tactCoverMinHeadY = std::min(sbState.tactCoverMinHeadY, charCtrl.headWorldPos.y);
                aimCamYawRad(glm::radians(-152.0f), 0.12f, 1.5f);
            } else if (stT < 2.85f) {
                inp.coverMode  = cybr::motion::CoverMode::LowPeekFire;
                inp.weaponFire = (stT >= 1.65f && stT <= 2.55f);
                aimCamYawRad(glm::radians(-144.0f), 0.12f, 1.5f);
            } else {
                inp.coverMode = cybr::motion::CoverMode::LowHide;
                aimCamYawRad(glm::radians(-152.0f), 0.12f, 1.5f);
            }
            if (stT >= 3.40f) { sbState.tactCoverDone = true; nextMegaStage(18, "ACT 2: Dodge Roll -> High Cover Corner Peek Fire"); }
        } else if (stg == 18) {
            if (stT < 1.15f && std::hypot(px - 3.20f, pz - 3.30f) > 0.36f) {
                steerTo(3.20f, 3.30f, false, 0.35f); inp.weaponType = 1;
                inp.camZoomBias = +0.35f;
                aimCamYawRad(glm::radians(138.0f), 0.12f, 1.5f);
            } else if (stT < 1.40f) {
                steerTo(3.20f, 3.30f, false, 0.0f);
                inp.tacticalAction = cybr::motion::TacticalAction::CombatDodgeRoll; inp.weaponType = 1;
                inp.camZoomBias = +0.40f;
                aimCamYawRad(glm::radians(138.0f), 0.12f, 1.5f);
            } else if (stT < 2.20f) {
                inp.weaponType = 1;
                inp.camZoomBias = +0.40f;
                aimCamYawRad(glm::radians(138.0f), 0.12f, 1.5f);
            } else if (!sbState.tactHighPeekDone && std::hypot(px - 5.35f, pz - 3.72f) > 0.16f && stT < 3.65f) {
                steerTo(5.35f, 3.72f, false, 0.42f); inp.weaponType = 1;
                inp.camZoomBias = +0.30f;
                aimCamYawRad(glm::radians(-142.0f), 0.12f, 1.5f);
            } else {
                inp.weaponType = 1; inp.weaponAds = true;
                inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
                inp.coverMode  = cybr::motion::CoverMode::HighPeekRight;
                inp.weaponFire = (stT >= 3.15f && stT <= 4.35f);
                inp.camZoomBias = +0.25f;
                aimCamYawRad(glm::radians(-148.0f), 0.12f, 1.5f);
                if (stT >= 4.10f) sbState.tactHighPeekDone = true;
            }
            if (stT >= 4.85f) { sbState.tactHighPeekDone = true; nextMegaStage(19, "ACT 2: Step Clear -> Airborne Max Payne Dive-Shoot"); }
        } else if (stg == 19) {
            if (stT < 2.40f && std::hypot(px - 2.40f, pz - 5.15f) > 0.35f) {
                steerTo(2.40f, 5.15f, false, 0.45f); inp.weaponType = 1; inp.weaponAds = false;
                inp.camZoomBias = +0.35f;
                aimCamYawRad(glm::radians(-136.0f), 0.12f, 1.5f);
            } else {
                if (stT < 2.40f) { sbState.actionStageStartT = t - 2.40f; }
                const f32 dT = t - (sbState.actionStageStartT + 2.40f);
                const f32 dur = 1.75f;
                const f32 u = std::clamp(dT / dur, 0.0f, 1.0f);
                inp.weaponType = 1; inp.weaponAds = true;
                inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
                inp.tacticalAction = cybr::motion::TacticalAction::DiveShoot;
                inp.actionPhase01  = u;
                inp.weaponFire     = (u >= 0.14f && u <= 0.56f);
                inp.camZoomBias    = +0.40f;
                aimCamYawRad(glm::radians(-128.0f), 0.12f, 1.5f);
                if (u >= 0.55f) sbState.megaDiveShootDone = true;
                if (dT >= dur) nextMegaStage(20, "ACT 3: Sling MK18 -> Sprint to Martial Arts & Crate Stack");
            }
        } else if (stg == 20) {
            if (stT < 1.15f) {
                inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
                inp.tacticalAction = cybr::motion::TacticalAction::HolsterCarbine;
                inp.actionPhase01  = std::clamp(stT / 1.15f, 0.0f, 1.0f);
                inp.camZoomBias    = +0.15f;
                aimCamYawRad(glm::radians(-126.0f), 0.12f, 1.5f);
            } else {
                f32 dist = steerTo(-0.75f, 10.60f, true, 1.95f);
                if (dist < 2.10f) inp.sprint = false;
                inp.camZoomBias = +0.25f;
                aimCamYawRad(glm::radians(-116.0f), 0.12f, 1.5f);
                if ((dist < 0.34f && telNow.speed < 1.0f) || stT > 5.40f) nextMegaStage(21, "ACT 3: 3-Hit Boxing Combo (Jab-Cross-Hook)");
            }

        // ===================== ACT 3: MARTIAL ARTS BOXING, 360 SPIN-KICK & CRATE SMASH =====================
        } else if (stg == 21) {
            const f32 dur = 1.85f;
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::MeleeBoxingCombo;
            inp.actionPhase01  = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.camZoomBias    = +0.15f;
            aimCamYawRad(glm::radians(-116.0f), 0.12f, 1.5f); // Clear of TrussLegS_0 pillar!
            if (stT >= dur) { sbState.megaBoxingDone = true; nextMegaStage(22, "ACT 3: 360 Spinning Tornado Roundhouse Kick"); }
        } else if (stg == 22) {
            const f32 dur = 1.40f;
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::MeleeSpinKick;
            inp.actionPhase01  = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.camZoomBias    = +0.35f;
            aimCamYawRad(glm::radians(-114.0f), 0.12f, 1.5f);
            if (stT >= dur) { sbState.megaSpinKickDone = true; nextMegaStage(23, "ACT 3: Push-Kick Smashing Dynamic Physics Crates"); }
        } else if (stg == 23) {
            const f32 dur = 1.25f;
            const f32 u = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::MeleeStrike;
            inp.actionPhase01  = u;
            if (!sbState.tactMeleeDone && u >= 0.36f) { inp.meleeSmashPulse = true; sbState.tactMeleeDone = true; }
            inp.camZoomBias = +0.30f;
            aimCamYawRad(glm::radians(-118.0f), 0.12f, 1.5f);
            if (stT >= dur) nextMegaStage(24, "ACT 4: Walk to Articulated 1969 Dodge Charger Door");

        // ===================== ACT 4: ARTICULATED 1969 DODGE CHARGER ENTER / DRIVE / EXIT =====================
        } else if (stg == 24) {
            const glm::vec3 waitW = charCtrl.chargerDoorWaitWorld();
            f32 dist = steerTo(waitW.x, waitW.z, false, 0.65f);
            aimCamYawRad(glm::radians(-44.0f), 0.12f, 1.5f);
            inp.camZoomBias = +0.25f;
            if (dist < 0.28f || stT > 2.40f) nextMegaStage(25, "ACT 4: Enter 1969 Dodge Charger R/T");
        } else if (stg == 25) {
            const f32 dur = 2.60f;
            const f32 u = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::EnterCar;
            inp.actionPhase01  = u;
            if (u < 0.06f)      inp.carDoorOpen01 = 0.0f;
            else if (u < 0.36f) inp.carDoorOpen01 = (u - 0.06f) / 0.30f;
            else if (u < 0.78f) inp.carDoorOpen01 = 1.0f;
            else                inp.carDoorOpen01 = std::max(0.0f, 1.0f - (u - 0.78f) / 0.18f);
            inp.camZoomBias = +0.10f;
            aimCamYawRad(glm::radians(-42.0f), 0.12f, 1.5f); // Front-North 3/4 view straight into open doorway & face!
            if (stT >= dur) { sbState.tactCarEntered = true; nextMegaStage(26, "ACT 4: Drive 1969 Dodge Charger East"); }
        } else if (stg == 26) {
            const f32 dur = 3.55f;
            const f32 u = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.tacticalAction   = cybr::motion::TacticalAction::SeatedDrive;
            inp.actionPhase01    = u;
            inp.carDoorOpen01    = 0.0f;
            inp.carDriveSpeedMps = (stT < 2.65f) ? 4.45f : 0.0f;
            inp.steerWheelRad    = 0.26f * std::sin(glm::two_pi<f32>() * u * 1.5f);
            inp.camZoomBias      = +0.35f;
            aimCamYawRad(glm::radians(stT < 1.85f ? -36.0f : -28.0f), 0.12f, 1.5f);
            sbState.tactCarDriveDistM = std::max(sbState.tactCarDriveDistM, charCtrl.actionCarPos().x - (-1.5f));
            if (sbState.tactCarDriveDistM >= 6.0f) sbState.tactCarDriven = true;
            if (stT >= dur) nextMegaStage(27, "ACT 4: Exit 1969 Dodge Charger R/T");
        } else if (stg == 27) {
            const f32 dur = 2.50f;
            const f32 u = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::ExitCar;
            inp.actionPhase01  = u;
            if (u < 0.04f)      inp.carDoorOpen01 = 0.0f;
            else if (u < 0.24f) inp.carDoorOpen01 = (u - 0.04f) / 0.20f;
            else if (u < 0.74f) inp.carDoorOpen01 = 1.0f;
            else                inp.carDoorOpen01 = std::max(0.0f, 1.0f - (u - 0.74f) / 0.22f);
            inp.camZoomBias = +0.15f;
            aimCamYawRad(glm::radians(-34.0f), 0.12f, 1.5f);
            if (stT >= dur) { sbState.tactCarExited = true; nextMegaStage(28, "ACT 5: Jog Ahead of Parked Charger -> 1.56m Mantle"); }
        } else if (stg == 28) {
            f32 dist = (px < charCtrl.actionCarPos().x + 2.8f)
                ? steerTo(charCtrl.actionCarPos().x + 3.4f, 11.4f, true, 0.0f)
                : steerTo(14.2f, 13.4f, true, 0.0f);
            inp.camZoomBias = +0.40f;
            aimCamYawRad(glm::radians(164.0f), 0.12f, 1.5f);
            if ((px >= 13.2f && std::abs(pz - 13.4f) < 0.8f) || stT > 3.20f) nextMegaStage(29, "ACT 5: 1.56m Cyber Wall Mantle");

        // ===================== ACT 5: CLASSIC PARKOUR (MANTLE + 7-RUNG LADDER + SKYDECK ROLL + LOTUS SEVEN VAULT) =====================
        } else if (stg == 29) {
            steerTo(19.0f, 13.40f, true, 0.0f);
            inp.camZoomBias = +0.45f;
            aimCamYawRad(glm::radians(164.0f), 0.12f, 1.5f); // Unobstructed South-West side-3/4 (ClimbMantleBlock is East!)
            if (py > 1.35f && px > 16.35f && telNow.parkourMode.empty()) {
                sbState.mantleReached = true;
                nextMegaStage(30, "ACT 5: 7-Rung Vertical Neon Ladder to 3.74m Skydeck");
            }
        } else if (stg == 30) {
            if (px < 18.9f && std::abs(pz - 13.40f) > 0.12f) {
                steerTo(18.5f, 13.40f, false, 0.30f);
            } else {
                steerTo(23.5f, 13.40f, false, 0.0f);
            }
            inp.camZoomBias = +0.55f;
            aimCamYawRad(glm::radians(162.0f), 0.12f, 1.5f); // Clear South side-3/4 view of 7-rung climb (LadderTowerBlock is East!)
            if (py > 3.45f && px > 20.55f && telNow.parkourMode.empty()) {
                sbState.ladderReached = true;
                nextMegaStage(31, "ACT 5: 3.74m Skydeck Leap & Shoulder Roll");
            }
        } else if (stg == 31) {
            steerTo(29.5f, 13.40f, true, 0.0f);
            inp.camZoomBias = +0.55f;
            aimCamYawRad(glm::radians(px > 24.4f ? -142.0f : 166.0f), 0.12f, 1.5f); // Swing cleanly to Front-Right 3/4 once clear of Skydeck!
            if (telNow.parkourMode == "roll") sbState.rollReached = true;
            if (py < 0.25f && px > 27.6f && telNow.parkourMode.empty()) {
                nextMegaStage(32, "ACT 5: Scarlet Lotus Seven S2 Bonnet 1-Hand Speed-Vault");
            }
        } else if (stg == 32) {
            steerTo(36.5f, 13.40f, true, 0.0f);
            inp.camZoomBias = +0.45f;
            aimCamYawRad(glm::radians(-142.0f), 0.12f, 1.5f); // Front-Right 3/4 hero angle on Lotus Seven Vault!
            if (px > 34.0f && telNow.parkourMode.empty()) {
                sbState.carVaultCleared = true;
                nextMegaStage(33, "ACT 6A: High-Speed Sprint + Tactical Slide to Next-Gen Parkour Wing");
            }

        // ===================== ACT 6A: NEXT-GEN PARKOUR WING (WALL-RUN, FRONT-FLIP, 2-STAGE MANTLE, ZIPLINE, ROPE SWING) =====================
        } else if (stg == 33) {
            f32 dist = 99.0f;
            if (px > 31.5f && pz < 16.45f) {
                steerTo(33.2f, 16.95f, false, 0.0f);
                inp.camZoomBias = +0.30f;
                aimCamYawRad(glm::radians(-140.0f), 0.12f, 1.5f);
            } else if (px > 9.6f && pz < 17.6f) {
                steerTo(9.3f, 16.95f, true, 0.0f);
                if (!sbState.megaTransitSlideDone && px < 23.0f && px > 19.5f && telNow.speed > 2.6f) {
                    inp.slidePressed = true;
                    sbState.megaTransitSlideDone = true;
                }
                inp.camZoomBias = +0.35f;
                aimCamYawRad(glm::radians(-132.0f), 0.12f, 1.5f);
            } else {
                dist = steerTo(10.65f, 19.12f, false, 0.75f);
                inp.camZoomBias = +0.35f;
                aimCamYawRad(glm::radians(-144.0f), 0.12f, 1.5f);
            }
            if ((dist < 0.36f && px < 11.4f && pz > 18.86f) || stT > 13.50f) {
                nextMegaStage(34, "ACT 6A: 33-deg Banked Wall-Run Left along Neon Wall");
            }
        } else if (stg == 34) {
            const f32 dur = 1.95f;
            inp.tacticalAction    = cybr::motion::TacticalAction::WallRunLeft;
            inp.actionPhase01     = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.hasInteractTarget = true;
            inp.interactTargetW   = glm::vec3(11.0f, 1.15f, 18.40f);
            inp.interactYawRad    = glm::half_pi<f32>();
            inp.camZoomBias       = +0.40f;
            aimCamYawRad(glm::radians(-144.0f), 0.12f, 1.5f);
            if (stT >= dur) { sbState.megaWallRunDone = true; nextMegaStage(35, "ACT 6A: Newtonian g=9.81 360 Front-Flip -> 2.25m Ledge Tower"); }
        } else if (stg == 35) {
            if (stT < 0.45f) {
                steerTo(18.10f, 20.40f, false, 0.25f);
                inp.camZoomBias = +0.40f;
                aimCamYawRad(glm::radians(-158.0f), 0.12f, 1.5f);
            } else if (stT < 1.80f) {
                inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(90.0f);
                inp.tacticalAction = cybr::motion::TacticalAction::AcroFrontFlip;
                inp.actionPhase01  = std::clamp((stT - 0.45f) / 1.35f, 0.0f, 1.0f);
                inp.camZoomBias    = +0.45f;
                aimCamYawRad(glm::radians(-160.0f), 0.12f, 1.5f);
            } else {
                f32 dist = steerTo(19.82f, 20.40f, false, 0.45f);
                inp.camZoomBias = +0.40f;
                aimCamYawRad(glm::radians(164.0f), 0.12f, 1.5f);
                if (dist < 0.24f || stT > 3.25f) nextMegaStage(36, "ACT 6A: 2-Stage Ledge-Hang, Shimmy & Muscle Pull-Up Mantle");
            }
        } else if (stg == 36) {
            const f32 dur = 2.95f;
            inp.tacticalAction    = cybr::motion::TacticalAction::LedgeHangMantle;
            inp.actionPhase01     = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.hasInteractTarget = true;
            inp.interactTargetW   = glm::vec3(20.50f, 2.25f, 20.40f);
            inp.interactYawRad    = glm::half_pi<f32>();
            inp.camZoomBias       = +0.40f;
            aimCamYawRad(glm::radians(164.0f), 0.12f, 1.5f); // Clear South side-3/4 view (LedgeTowerBlock is East!)
            if (stT >= dur) { sbState.megaLedgeHangDone = true; nextMegaStage(37, "ACT 6A: Jog Across 2.25m Deck -> Zipline Launch"); }
        } else if (stg == 37) {
            f32 dist = steerTo(24.20f, 20.40f, false, 0.55f);
            inp.camZoomBias = +0.45f;
            aimCamYawRad(glm::radians(-140.0f), 0.12f, 1.5f);
            if (dist < 0.30f || stT > 1.85f) nextMegaStage(38, "ACT 6A: 8.4m Overhead Zipline Trolley Ride");
        } else if (stg == 38) {
            const f32 dur = 2.50f;
            inp.tacticalAction    = cybr::motion::TacticalAction::ZiplineRide;
            inp.actionPhase01     = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.hasInteractTarget = true;
            inp.interactTargetW   = glm::vec3(24.75f, 4.15f, 20.40f);
            inp.interactYawRad    = glm::half_pi<f32>();
            inp.camZoomBias       = +0.55f;
            aimCamYawRad(glm::radians(-136.0f), 0.12f, 1.5f);
            if (stT >= dur) { sbState.megaZiplineDone = true; nextMegaStage(39, "ACT 6A: Jog to Pendulum Rope Launch Edge"); }
        } else if (stg == 39) {
            f32 dist = steerTo(35.85f, 20.40f, false, 0.55f);
            inp.camZoomBias = +0.60f;
            aimCamYawRad(glm::radians(-146.0f), 0.12f, 1.5f);
            if (dist < 0.30f || stT > 1.75f) nextMegaStage(40, "ACT 6A: Real Harmonic Pendulum Rope Swing + Release 360 Front-Flip");
        } else if (stg == 40) {
            const f32 dur = 3.05f;
            inp.tacticalAction    = cybr::motion::TacticalAction::RopeSwing;
            inp.actionPhase01     = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.hasInteractTarget = true;
            inp.interactTargetW   = glm::vec3(39.00f, 5.45f, 20.40f);
            inp.interactYawRad    = glm::half_pi<f32>();
            inp.camZoomBias       = +0.85f;
            aimCamYawRad(glm::radians(-150.0f), 0.12f, 1.5f); // Unobstructed Front-South-East sweep of entire rope arc + flip!
            if (stT >= dur) { sbState.megaRopeSwingDone = true; nextMegaStage(41, "ACT 6B: Sprint Down Exit Ramp -> South Boulevard Impact Crosswalk"); }

        // ===================== ACT 6B: GRAND CLIMAX — CHARGER IMPACT 0.0N EUPHORIA RAGDOLL + GET-UP + VICTORY FINALE =====================
        } else if (stg == 41) {
            if (px < 50.6f && pz > 17.5f) {
                steerTo(51.4f, 20.4f, true, 0.0f);
                inp.camZoomBias = +0.45f;
                aimCamYawRad(glm::radians(-144.0f), 0.12f, 1.5f);
            } else if (px > 46.0f && pz > 15.8f) {
                steerTo(49.5f, 15.4f, true, 0.0f);
                inp.camZoomBias = +0.45f;
                aimCamYawRad(glm::radians(-162.0f), 0.12f, 1.5f);
            } else {
                f32 dist = steerTo(40.5f, 13.15f, true, 1.00f);
                inp.camZoomBias = +0.55f;
                aimCamYawRad(glm::radians(-134.0f), 0.12f, 1.5f);
                if (dist < 0.70f || stT > 8.50f) {
                    nextMegaStage(42, "ACT 6B: Live Moving 1969 Dodge Charger Impact -> 0.0N Ragdoll -> Floor-Push Get-Up!");
                }
            }
        } else if (stg == 42) {
            inp.launchChargerCar = true;
            if (charCtrl.isActionCarHitDone()) sbState.carImpactDone = true;
            if (sbState.carImpactDone && telNow.isKo) sbState.chargerKoObserved = true;
            inp.camZoomBias = +0.55f;
            if (!sbState.carImpactDone && !telNow.isKo && !telNow.isGetup) {
                f32 dist = steerTo(40.5f, 13.15f, false, 0.80f);
                if (dist < 0.45f) { inp.moveForward = 0.0f; inp.moveRight = 0.0f; }
                aimCamYawRad(glm::radians(-134.0f), 0.12f, 1.5f);
            } else {
                aimCamYawRad(glm::radians(-46.0f), 0.10f, 1.5f);
                if (sbState.chargerKoObserved && telNow.getupDone && !telNow.isKo && !telNow.isGetup) {
                    sbState.getupCompleted = true;
                    nextMegaStage(43, "ACT 6B: EmoteVictoryCheer Finale!");
                }
            }
        } else if (stg == 43) {
            const f32 dur = 1.25f;
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(135.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::EmoteVictoryCheer;
            inp.actionPhase01  = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.camZoomBias    = +0.20f;
            aimCamYawRad(glm::radians(-45.0f), 0.12f, 1.5f);
            if (stT >= dur) nextMegaStage(44, "ACT 6B: Finale Newtonian 360 Back-Flip!");
        } else if (stg == 44) {
            const f32 dur = 1.35f;
            inp.strafeLock = true; inp.hasAimYawOverride = true; inp.aimYawOverrideRad = glm::radians(135.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::AcroBackFlip;
            inp.actionPhase01  = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.camZoomBias    = +0.45f;
            aimCamYawRad(glm::radians(-76.0f), 0.12f, 1.5f);
            if (stT >= dur) {
                sbState.megaFinaleDone = true;
                sbState.actionDoneFrame = f;
                nextMegaStage(45, "ULTIMATE MEGA SHOWCASE COMPLETE!");
            }
        } else {
            inp.camZoomBias = +0.25f;
            aimCamYawRad(glm::radians(-48.0f), 0.12f, 2.0f);
        }
        return;
    }
    if (cfg.tacticalDemo) {
        sbState.tacticalDemoMode = true;
        sbState.skipCircle       = true;
        inp.carStageCourtyard    = true;
        inp.suppressAutoParkour  = true; // Prevent auto-mantle over Cyber Terminal, Loot Crate, and Low Cover Barrier!
        inp.consoleActivated     = sbState.tactTerminalDone;

        auto steerTo = [&](f32 tx, f32 tz, bool doSprint, f32 slowDist = 0.75f) -> f32 {
            glm::vec3 delta(tx - px, 0.0f, tz - pz);
            f32 dist = glm::length(delta);
            if (dist > 0.06f) {
                steerWorldDir(delta / dist);
                inp.sprint = doSprint && (dist > std::max(0.85f, slowDist));
                if (slowDist > 0.05f && dist < slowDist) {
                    f32 sc = std::clamp(dist / slowDist, 0.25f, 1.0f);
                    inp.moveForward *= sc;
                    inp.moveRight   *= sc;
                }
            }
            return dist;
        };
        auto nextTactStage = [&](int nextStage, const char* msg) {
            sbState.actionStage       = nextStage;
            sbState.actionStageStartT = t;
            AETHER_INFO("TacticalShowcase", "f=%u (t=%.2fs) pos=(%.2f,%.2f,%.2f): -> Stage %d (%s)",
                        f, t, px, py, pz, nextStage, msg);
        };
        const f32 stT = t - sbState.actionStageStartT;

        // Default persistent gear loadout across stages:
        // MK18 slung on back until drawn (Stage 6) and re-slung in Stage 13; 2011 Pistol on crate until picked up (Stage 3), then holstered on hip from Stage 6 onward!
        inp.showBackSlingRifle = (sbState.actionStage < 6 || sbState.actionStage >= 14);
        inp.pistolMode         = (sbState.actionStage < 3) ? 1u : ((sbState.actionStage >= 6) ? 4u : 2u);

        if (sbState.actionStage == 0) {
            // Stage 0: Approach glowing Cyber Security Terminal at (-7.22, 1.24, 5.4)
            f32 dist = steerTo(-6.50f, 5.40f, false, 0.65f);
            aimCamYawRad(glm::radians(-148.0f), 0.16f, 4.0f);
            inp.camZoomBias = -0.35f;
            if (dist < 0.26f || stT > 1.35f) {
                nextTactStage(1, "Cyber Security Terminal 6-DOF Palm Tap");
            }
        } else if (sbState.actionStage == 1) {
            // Stage 1: 6-DOF Right-Hand Point-Tap on glowing console screen (flashes amber -> electric cyan!)
            const f32 dur = 1.80f;
            const f32 u = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.strafeLock        = true;
            inp.hasAimYawOverride = true;
            inp.aimYawOverrideRad = glm::radians(-90.0f);
            inp.tacticalAction    = cybr::motion::TacticalAction::TerminalInteract;
            inp.actionPhase01     = u;
            inp.hasInteractTarget = true;
            inp.interactTargetW   = glm::vec3(-7.16f, 1.24f, 5.40f);
            inp.camZoomBias       = -0.55f;
            aimCamYawRad(glm::radians(-148.0f), 0.16f, 4.0f);
            if (u >= 0.46f) {
                sbState.tactTerminalDone = true;
                inp.consoleActivated = true;
            }
            if (stT >= dur) {
                nextTactStage(2, "Approach Glowing Cyber Loot Crate");
            }
        } else if (sbState.actionStage == 2) {
            // Stage 2: Walk cleanly right up to (-5.30, 5.40) — flush at capsule clearance (-5.34) from crate lid (-5.03) for effortless bent-elbow grab!
            f32 dist = steerTo(-5.30f, 5.40f, false, 0.35f);
            aimCamYawRad(glm::radians(-152.0f), 0.16f, 4.2f);
            inp.camZoomBias = -0.05f;
            if (dist < 0.08f || stT > 1.75f) {
                nextTactStage(3, "Athletic Flat-Foot Squat & 6-DOF Loot Pickup (CYBR-2011 Pistol)");
            }
        } else if (sbState.actionStage == 3) {
            // Stage 3: Flat-Foot Squat + 6-DOF Right-Hand Reach lifting gleaming 3D CYBR-2011 Pistol off crate!
            const f32 dur = 2.05f;
            const f32 u = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.strafeLock        = true;
            inp.hasAimYawOverride = true;
            inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.tacticalAction    = cybr::motion::TacticalAction::LootPickup;
            inp.actionPhase01     = u;
            inp.hasInteractTarget = true;
            inp.interactTargetW   = glm::vec3(-4.96f, 0.58f, 5.40f);
            inp.pistolMode        = (u < 0.38f) ? 1u : 2u;
            inp.camZoomBias       = +0.05f;
            aimCamYawRad(glm::radians(-152.0f), 0.16f, 4.0f);
            if (u >= 0.50f) sbState.tactLootDone = true;
            if (stT >= dur) {
                nextTactStage(4, "360-deg Close-Up Inspect (CYBR-2011 Pistol)");
            }
        } else if (sbState.actionStage == 4) {
            // Stage 4: Close-up 360-style InspectItem rotating gleaming CYBR-2011 in both hands!
            const f32 dur = 2.75f;
            const f32 u = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.strafeLock        = true;
            inp.hasAimYawOverride = true;
            inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.tacticalAction    = cybr::motion::TacticalAction::InspectItem;
            inp.actionPhase01     = u;
            inp.pistolMode        = 3u;
            inp.camZoomBias       = -0.05f; // stacks with InspectItem -1.05m tight close-up!
            aimCamYawRad(glm::radians(-124.0f), 0.18f, 4.5f);
            if (u >= 0.55f) sbState.tactInspectDone = true;
            if (stT >= dur) {
                nextTactStage(5, "CYBR-2011 2-Hand Isosceles ADS + Live Burst -> Hip Holster");
            }
        } else if (sbState.actionStage == 5) {
            // Stage 5: 2-Hand Isosceles Pistol ADS + Burst Fire (0..2.2s) -> Hip Holster (2.2..3.2s)
            inp.strafeLock        = true;
            inp.hasAimYawOverride = true;
            inp.aimYawOverrideRad = glm::radians(90.0f);
            if (stT < 2.20f) {
                inp.weaponType  = 3; // CYBR-2011 Pistol
                inp.weaponAds   = true;
                inp.weaponFire  = (stT >= 0.45f && stT <= 0.85f) || (stT >= 1.35f && stT <= 1.75f);
                inp.pistolMode  = 2u;
                inp.camZoomBias = -0.32f;
                const f32 camD  = (stT < 1.15f) ? 132.0f : -132.0f;
                aimCamYawRad(glm::radians(camD), 0.16f, 5.2f);
            } else {
                const f32 hu = std::clamp((stT - 2.20f) / 0.95f, 0.0f, 1.0f);
                inp.tacticalAction = cybr::motion::TacticalAction::HolsterPistol;
                inp.actionPhase01  = hu;
                inp.pistolMode     = (hu < 0.94f) ? 2u : 4u;
                inp.camZoomBias    = -0.25f;
                aimCamYawRad(glm::radians(134.0f), 0.16f, 4.8f);
            }
            if (stT >= 3.20f) {
                nextTactStage(6, "Unsling CYBR-MK18 Carbine from Back Sling");
            }
        } else if (sbState.actionStage == 6) {
            // Stage 6: Over-shoulder DrawCarbine unclipping real 3D MK18 off Spine2 into 2-hand ready!
            const f32 dur = 1.45f;
            const f32 u = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.strafeLock        = true;
            inp.hasAimYawOverride = true;
            inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.tacticalAction    = cybr::motion::TacticalAction::DrawCarbine;
            inp.actionPhase01     = u;
            inp.showBackSlingRifle = false;
            inp.camZoomBias       = -0.30f;
            aimCamYawRad(glm::radians(132.0f), 0.18f, 4.5f);
            if (stT >= dur) {
                nextTactStage(7, "Standing MK18 ADS Hero Close-Up (Open Elbows + 0.0mm Grips + Trigger Pull)");
            }
        } else if (sbState.actionStage == 7) {
            // Stage 7: Tight 3/4 orbit showcasing 0.0mm palm locks, curled fingers, open elbows & live burst fire!
            inp.weaponType        = 1; // CYBR-MK18 Carbine
            inp.weaponAds         = true;
            inp.strafeLock        = true;
            inp.hasAimYawOverride = true;
            inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.weaponFire        = (stT >= 0.35f && stT <= 0.95f) || (stT >= 1.75f && stT <= 2.35f);
            inp.camZoomBias       = -0.38f;
            const f32 camD        = (stT < 1.35f) ? 130.0f : -132.0f;
            aimCamYawRad(glm::radians(camD), 0.15f, 5.2f);
            if (stT >= 2.85f) {
                nextTactStage(8, "Tactical Magazine Reload (Detached 3D FDE PMAG + Bolt Slap)");
            }
        } else if (sbState.actionStage == 8) {
            // Stage 8: Tight FRONT-RIGHT 3/4 close-up (-128 deg — 100% unobstructed view!) on Tactical Magazine Reload with real detached 3D FDE PMAG!
            const f32 dur = 2.65f;
            const f32 u = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.weaponType        = 1;
            inp.weaponAds         = true;
            inp.strafeLock        = true;
            inp.hasAimYawOverride = true;
            inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.tacticalAction    = cybr::motion::TacticalAction::ReloadWeapon;
            inp.actionPhase01     = u;
            inp.camZoomBias       = -0.35f;
            aimCamYawRad(glm::radians(-128.0f), 0.18f, 5.5f);
            if (u >= 0.65f) sbState.tactReloadDone = true;
            if (stT >= dur) {
                nextTactStage(9, "Tactical Crouch-Walk While Shooting (Forward + Strafe L/R)");
            }
        } else if (sbState.actionStage == 9) {
            // Stage 9: Tactical walk around South side of Loot Crate (-4.60, 5.40) into open lane (-2.20, 5.40) without triggering sprint-slide,
            // then Crouch-Walk While Shooting all the way to Low Cover Barrier (4.55, 5.40)!
            if (px < -2.35f && stT < 3.40f) {
                if (px < -3.85f) steerTo(-3.65f, 6.35f, false, 0.0f);
                else             steerTo(-2.10f, 5.40f, false, 0.0f);
                inp.weaponType = 1;
                inp.weaponAds  = true;
                aimCamYawRad(glm::radians(122.0f), 0.14f, 4.2f);
                return;
            }
            inp.weaponType        = 1;
            inp.weaponAds         = true;
            inp.crouchHeld        = true;
            inp.strafeLock        = true;
            inp.hasAimYawOverride = true;
            inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.camZoomBias       = +0.62f; // Full head-to-toe crouched walking + bent knees + shooting silhouette!
            sbState.tactCrouchMinHeadY = std::min(sbState.tactCrouchMinHeadY, charCtrl.headWorldPos.y);
            if (px < 1.65f && stT < 6.40f) {
                // Crouch-walk steadily East (+X) down the firing lane while firing live MK18 bursts!
                inp.moveForward = 1.0f;
                inp.moveRight   = std::clamp((5.40f - pz) * 0.9f, -0.4f, 0.4f);
                inp.weaponFire  = (std::fmod(stT, 1.05f) < 0.58f);
                aimCamYawRad(glm::radians(138.0f), 0.14f, 4.2f);
            } else if (px < 3.45f && stT < 7.90f) {
                // Crouch-walk + strafe while firing burst, framing from front-right 3/4!
                inp.moveForward = 0.85f;
                inp.moveRight   = (pz > 5.75f) ? -0.55f : +0.55f;
                inp.weaponFire  = (std::fmod(stT, 0.95f) < 0.52f);
                aimCamYawRad(glm::radians(-130.0f), 0.15f, 4.8f);
            } else {
                // Close snugly right behind the 1.08m Low Cover Barrier at (4.30, 5.40) while crouched!
                steerTo(4.30f, 5.40f, false, 0.45f);
                inp.strafeLock        = false;
                inp.hasAimYawOverride = false;
                aimCamYawRad(glm::radians(126.0f), 0.15f, 4.2f);
                if (std::hypot(px - 4.30f, pz - 5.40f) < 0.24f || stT > 9.40f) {
                    sbState.tactCrouchShootDone = true;
                    nextTactStage(10, "Hiding Behind 1.08m Low Cover Barrier -> Pop-Up Peek & Fire -> Conceal");
                }
                return;
            }
            if (px > 0.5f) sbState.tactCrouchShootDone = true;
        } else if (sbState.actionStage == 10) {
            // Stage 10: Low Cover Concealed Hide (0..1.75s) -> Pop-Up Peek & Fire (1.75..3.55s) -> Drop Back into Cover (3.55..4.60s)!
            inp.weaponType        = 1;
            inp.weaponAds         = true;
            inp.strafeLock        = true;
            inp.hasAimYawOverride = true;
            inp.aimYawOverrideRad = glm::radians(90.0f);
            inp.camZoomBias       = -0.15f;
            if (stT < 1.75f) {
                inp.coverMode = cybr::motion::CoverMode::LowHide;
                sbState.tactCoverMinHeadY = std::min(sbState.tactCoverMinHeadY, charCtrl.headWorldPos.y);
                aimCamYawRad(glm::radians(136.0f), 0.16f, 4.5f);
            } else if (stT < 3.55f) {
                inp.coverMode  = cybr::motion::CoverMode::LowPeekFire;
                inp.weaponFire = (stT >= 2.15f && stT <= 3.15f);
                aimCamYawRad(glm::radians(124.0f), 0.16f, 4.5f);
            } else {
                inp.coverMode = cybr::motion::CoverMode::LowHide;
                sbState.tactCoverMinHeadY = std::min(sbState.tactCoverMinHeadY, charCtrl.headWorldPos.y);
                aimCamYawRad(glm::radians(138.0f), 0.16f, 4.5f);
            }
            if (stT >= 4.55f) {
                sbState.tactCoverDone = true;
                nextTactStage(11, "Combat Dodge Roll North -> High Cover Pillar Right-Corner Peek Fire");
            }
        } else if (sbState.actionStage == 11) {
            // Stage 11: Step cleanly to open (3.45, 3.30) -> Combat Dodge Roll -> Position behind 2.35m High Cover Pillar (5.35, 3.72) -> HighPeekRight ADS Fire!
            if (stT < 1.05f) {
                steerTo(3.45f, 3.30f, false, 0.0f);
                inp.weaponType = 1;
                aimCamYawRad(glm::radians(128.0f), 0.16f, 4.2f);
            } else if (stT < 1.30f) {
                steerTo(3.45f, 3.30f, false, 0.0f);
                inp.tacticalAction = cybr::motion::TacticalAction::CombatDodgeRoll;
                inp.weaponType = 1;
                aimCamYawRad(glm::radians(128.0f), 0.16f, 4.2f);
            } else if (!sbState.tactHighPeekDone && std::hypot(px - 5.35f, pz - 3.72f) > 0.12f && stT < 3.40f) {
                steerTo(5.35f, 3.72f, false, 0.42f);
                inp.weaponType = 1;
                aimCamYawRad(glm::radians(-152.0f), 0.16f, 4.2f);
            } else {
                // Behind High Cover Pillar corner (5.35, 3.72) -> +0.38m right lean puts torso clearly outside pillar edge!
                inp.weaponType        = 1;
                inp.weaponAds         = true;
                inp.strafeLock        = true;
                inp.hasAimYawOverride = true;
                inp.aimYawOverrideRad = glm::radians(90.0f);
                inp.coverMode         = cybr::motion::CoverMode::HighPeekRight;
                inp.weaponFire        = (stT >= 3.00f && stT <= 4.40f);
                inp.camZoomBias       = -0.20f;
                aimCamYawRad(glm::radians(-152.0f), 0.18f, 4.5f);
                if (stT >= 4.00f) sbState.tactHighPeekDone = true;
            }
            if (stT >= 5.15f) {
                sbState.tactHighPeekDone = true;
                nextTactStage(12, "Sling MK18 to Back -> Jog to Physics Crates");
            }
        } else if (sbState.actionStage == 12) {
            // Stage 12: Sling MK18 smoothly onto back (0..1.35s), then jog to Smashable Physics Crate Stack at (-0.52, 10.60)!
            if (stT < 1.35f) {
                inp.strafeLock        = true;
                inp.hasAimYawOverride = true;
                inp.aimYawOverrideRad = glm::radians(90.0f);
                inp.tacticalAction    = cybr::motion::TacticalAction::HolsterCarbine;
                inp.actionPhase01     = std::clamp(stT / 1.35f, 0.0f, 1.0f);
                aimCamYawRad(glm::radians(134.0f), 0.16f, 4.2f);
            } else {
                inp.showBackSlingRifle = true;
                // Step cleanly West past the Low Cover Barrier (x=5.2, z=5.4) before sprinting South-West to the Physics Crate Stack!
                f32 dist = std::hypot(px - (-0.55f), pz - 10.60f);
                if (px > 3.65f && pz < 6.0f) {
                    steerTo(3.20f, 3.95f, false, 0.0f);
                    aimCamYawRad(glm::radians(160.0f), 0.14f, 4.5f);
                } else {
                    dist = steerTo(-0.55f, 10.60f, true, 0.85f);
                    aimCamYawRad(glm::radians(174.0f), 0.16f, 5.2f); // Pre-align clean side-profile for Melee Crate Smash!
                }
                if (dist < 0.34f || stT > 6.50f) {
                    nextTactStage(13, "Tactical Melee Push-Kick Smashing Dynamic Physics Crates");
                }
            }
        } else if (sbState.actionStage == 13) {
            // Stage 13: Explosive Front Push-Kick smashing the 4 dynamic physics crates at (0.40, 10.60)!
            const f32 dur = 1.35f;
            const f32 u = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.showBackSlingRifle = true;
            inp.strafeLock         = true;
            inp.hasAimYawOverride  = true;
            inp.aimYawOverrideRad  = glm::radians(90.0f);
            inp.tacticalAction     = cybr::motion::TacticalAction::MeleeStrike;
            inp.actionPhase01      = u;
            if (!sbState.tactMeleeDone && u >= 0.36f) {
                inp.meleeSmashPulse = true;
                sbState.tactMeleeDone = true;
            }
            inp.camZoomBias = +0.35f;
            aimCamYawRad(glm::radians(174.0f), 0.18f, 6.0f); // Pure side-profile framing kicking leg + flying physics crate stack!
            if (stT >= dur) {
                nextTactStage(14, "Walk to 1969 Dodge Charger R/T Driver Door");
            }
        } else if (sbState.actionStage == 14) {
            // Stage 14: Walk cleanly to auto-measured zero-collision door-wait point (derived from door mesh AABB + character capsule radius!)
            const glm::vec3 waitW = charCtrl.chargerDoorWaitWorld();
            f32 dist = steerTo(waitW.x, waitW.z, false, 0.65f);
            aimCamYawRad(glm::radians(42.0f), 0.16f, 4.5f);
            inp.camZoomBias = 0.45f;
            if (dist < 0.28f || stT > 2.65f) {
                nextTactStage(15, "Enter 1969 Dodge Charger R/T (Zero-Collision Door Swing -> Duck In -> Shut Door)");
            }
        } else if (sbState.actionStage == 15) {
            // Stage 15: EnterCar — stands behind swing arc while door opens 0 -> 68 deg (u=0.06..0.36) -> ducks cleanly into open doorway -> sits -> shuts door!
            const f32 dur = 2.80f;
            const f32 u = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.tacticalAction    = cybr::motion::TacticalAction::EnterCar;
            inp.actionPhase01     = u;
            if (u < 0.06f)      inp.carDoorOpen01 = 0.0f;
            else if (u < 0.36f) inp.carDoorOpen01 = (u - 0.06f) / 0.30f;
            else if (u < 0.78f) inp.carDoorOpen01 = 1.0f;
            else                inp.carDoorOpen01 = std::max(0.0f, 1.0f - (u - 0.78f) / 0.18f);
            inp.camZoomBias = -0.35f; // Crisp tight view of driver door opening + boarding cabin!
            aimCamYawRad(glm::radians(42.0f), 0.16f, 4.2f);
            if (stT >= dur) {
                sbState.tactCarEntered = true;
                nextTactStage(16, "SeatedDrive 1969 Dodge Charger R/T Down South Boulevard (All 4 Wheels Spinning!)");
            }
        } else if (sbState.actionStage == 16) {
            // Stage 16: SeatedDrive — hands 10-and-2 turning steering wheel, 4 Magnum wheels spinning, twin headlights sweeping East down South Boulevard!
            const f32 dur = 4.20f;
            const f32 u = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.tacticalAction   = cybr::motion::TacticalAction::SeatedDrive;
            inp.actionPhase01    = u;
            inp.carDoorOpen01    = 0.0f;
            inp.carDriveSpeedMps = (stT < 3.15f) ? 4.45f : 0.0f; // Smooth acceleration -> cruise -> crisp brake stop around x ~ +10.2!
            inp.steerWheelRad    = 0.28f * std::sin(glm::two_pi<f32>() * u * 1.5f);
            inp.camZoomBias      = 0.15f;
            // Sweeping automotive hero camera: front-left 3/4 (-44 deg) looking into windshield & roaring nose -> side-rear 3/4 (+38 deg)!
            const f32 camD       = (stT < 2.20f) ? -44.0f : 38.0f;
            aimCamYawRad(glm::radians(camD), 0.12f, 3.6f);
            sbState.tactCarDriveDistM = std::max(sbState.tactCarDriveDistM, charCtrl.actionCarPos().x - (-1.5f));
            if (sbState.tactCarDriveDistM >= 6.0f) sbState.tactCarDriven = true;
            if (stT >= dur) {
                nextTactStage(17, "Exit 1969 Dodge Charger R/T (Open Door -> Climb Out -> Shut Door)");
            }
        } else if (sbState.actionStage == 17) {
            // Stage 17: ExitCar — door swings 68 deg open (u=0.04..0.24) -> ducks cleanly out to pWait behind swing arc (0.22..0.74) -> pushes door shut (0.74..0.96)!
            const f32 dur = 2.75f;
            const f32 u = std::clamp(stT / dur, 0.0f, 1.0f);
            inp.tacticalAction = cybr::motion::TacticalAction::ExitCar;
            inp.actionPhase01  = u;
            if (u < 0.04f)      inp.carDoorOpen01 = 0.0f;
            else if (u < 0.24f) inp.carDoorOpen01 = (u - 0.04f) / 0.20f;
            else if (u < 0.74f) inp.carDoorOpen01 = 1.0f;
            else                inp.carDoorOpen01 = std::max(0.0f, 1.0f - (u - 0.74f) / 0.22f);
            inp.camZoomBias = -0.35f;
            aimCamYawRad(glm::radians(42.0f), 0.16f, 4.2f);
            if (stT >= dur) {
                sbState.tactCarExited = true;
                sbState.actionDoneFrame = f;
                nextTactStage(18, "Tactical Open-World Showcase Complete — Alive Idle Beside Parked Charger!");
            }
        } else {
            // Stage 18: Triumphant poised Alive Idle beside parked 1969 Dodge Charger R/T!
            inp.carDoorOpen01 = 0.0f;
            inp.camZoomBias   = 0.15f;
            aimCamYawRad(glm::radians(34.0f), 0.12f, 2.5f);
        }
        return;
    }
    if (cfg.actionDemo) {
        sbState.actionDemoMode = true;
        sbState.skipCircle     = false;
        auto steerToPoint = [&](f32 tx, f32 tz, bool doSprint, f32 slowDist = 0.0f) -> f32 {
            glm::vec3 delta(tx - px, 0.0f, tz - pz);
            f32 dist = glm::length(delta);
            if (dist > 0.05f) {
                steerWorldDir(delta / dist);
                inp.sprint = doSprint && (dist > std::max(0.6f, slowDist));
                if (slowDist > 0.05f && dist < slowDist) {
                    f32 sc = std::clamp(dist / slowDist, 0.25f, 1.0f);
                    inp.moveForward *= sc;
                    inp.moveRight   *= sc;
                }
            }
            return dist;
        };
        auto enterStage = [&](int nextStage, const char* msg) {
            sbState.actionStage       = nextStage;
            sbState.actionStageStartT = t;
            AETHER_INFO("ActionShowcase", "f=%u (t=%.2fs) pos=(%.2f,%.2f,%.2f): -> Stage %d (%s)",
                        f, t, px, py, pz, nextStage, msg);
        };
        const f32 stageT = t - sbState.actionStageStartT;

        if (sbState.actionStage == 0) {
            // Brief poised Alive Idle on the Glowing Cyan Circle-Run Track Plaza
            aimCamYawRad(glm::radians(cfg.camInitYawDeg), 0.14f, 1.8f);
            if (t >= cfg.idleHoldSec) {
                sbState.circleInit = false;
                sbState.circleAngleAcc = 0.0f;
                enterStage(1, "360-deg Banked Circle Sprint");
            }
        } else if (sbState.actionStage == 1) {
            // STAGE 1: Full 360-deg Banked High-Speed Sprint around the Glowing Cyan Circle-Run Plaza!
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
            f32 desYaw = std::atan2(desDir.x, desDir.z);
            aimCamYawRad(desYaw - glm::radians(cfg.camCircleOffsetDeg), 0.15f, 3.6f);
            if (sbState.circleAngleAcc >= glm::two_pi<f32>() + 0.12f) {
                sbState.circleDoneFrame = f;
                enterStage(2, "Sharp Cut -> Tactical Firing Bay Sprint");
            }
        } else if (sbState.actionStage == 2) {
            // Sharp southbound cut across open floor into the Tactical Firing Bay + hard planted-foot braking stop!
            f32 dist = steerToPoint(2.2f, 5.4f, true, 1.35f);
            aimCamYawRad(glm::radians(32.0f), 0.12f, 2.8f);
            if (dist < 0.85f || stageT > 4.8f) {
                enterStage(3, "Hard Braking Stop & Face Targets");
            }
        } else if (sbState.actionStage == 3) {
            // Motion-Matching Hard Braking Stop + draw real 3D MK18 Carbine facing downrange Cyber-Targets (+X)!
            inp.strafeLock        = true;
            inp.hasAimYawOverride = true;
            inp.aimYawOverrideRad = glm::radians(90.0f);
            // Frame crisp 3/4 rear-right side profile (132 deg) so the FULL 0.78m MK18, both hands, and targets stay 100% unobstructed!
            aimCamYawRad(glm::radians(132.0f), 0.18f, 4.5f);
            if (stageT > 0.22f) {
                inp.weaponType = 1; // CYBR-MK18 Carbine
                inp.weaponAds  = true;
            }
            if ((telNow.speed < 0.35f && stageT > 0.55f) || stageT > 1.05f) {
                enterStage(4, "3D MK18 Gunfight + Tactical Strafe L/R & Backpedal");
            }
        } else if (sbState.actionStage == 4) {
            // STAGE 2: Real 3D MK18 Carbine 7-DOF ADS Gunfight with Muzzle Flash, Tracer Bolts, Recoil & Motion-Matching Combat Footwork!
            inp.weaponType        = 1; // CYBR-MK18 Carbine
            inp.weaponAds         = true;
            inp.strafeLock        = true;
            inp.hasAimYawOverride = true;
            inp.aimYawOverrideRad = glm::radians(90.0f); // Lock character & MK18 barrel DEAD-ON downrange Cyber-Targets (+X)!
            inp.weaponAimYawRel   = 0.0f;

            // Cinematic 3/4 RIGHT-SIDE hero camera sweep:
            //  0.0..2.1s: 3/4 rear-right (46 deg) — full profile of 3D MK18, both gripping hands, muzzle flash, tracers & Cyber-Targets!
            //  2.1..4.7s: smooth sweep around to 3/4 front-right (-36 deg -> looking back-left across her face, cheek weld & blazing MK18!)
            // Wait: camLookDir = (sin(camYaw), 0, cos(camYaw)), so camera sits at character - camLookDir * dist!
            //  - camYaw = +46 deg -> camera is at (-X, -Z) [rear-left? NO: sin(46)=+0.72, cos(46)=+0.69 -> cam is at (-0.72, -0.69) = rear-LEFT looking +X/+Z!]
            //  - camYaw = +134 deg -> sin(134)=+0.72, cos(134)=-0.69 -> cam is at (-0.72, +0.69) = REAR-RIGHT looking +X/-Z across her RIGHT SHOULDER & FULL MK18!!
            //  - camYaw = +34 deg  -> wait: at +134 deg camera is at REAR-RIGHT looking straight over the gleaming MK18 toward the Cyber-Targets!
            //  - camYaw = -142 deg -> sin(-142)=-0.62, cos(-142)=-0.79 -> cam is at (+0.62, +0.79) = FRONT-RIGHT looking back across her face, cheek weld & full 0.78m MK18!
            const f32 tgtCamDeg = (stageT < 1.65f) ? 132.0f : ((stageT < 3.05f) ? 164.0f : ((stageT < 4.55f) ? -144.0f : 122.0f));
            aimCamYawRad(glm::radians(tgtCamDeg), 0.14f, 4.8f);

            if (stageT < 0.55f) {
                inp.weaponFire = (stageT >= 0.15f && stageT <= 0.42f);
            } else if (stageT < 1.95f) {
                // Tactical Strafe Left (-Z) + burst!
                inp.moveRight  = -1.0f;
                inp.weaponFire = (stageT >= 0.78f && stageT <= 1.38f);
            } else if (stageT < 3.55f) {
                // Tactical Strafe Right (+Z) + burst!
                inp.moveRight  = +1.0f;
                inp.weaponFire = (stageT >= 2.35f && stageT <= 3.05f);
            } else if (stageT < 4.75f) {
                // Tactical Backpedal (-X) + suppressing burst!
                inp.moveForward = -1.0f;
                inp.weaponFire  = (stageT >= 3.80f && stageT <= 4.35f);
            } else {
                // Cease fire & cleanly holster MK18
                inp.weaponType        = 0;
                inp.weaponAds         = false;
                inp.strafeLock        = false;
                inp.hasAimYawOverride = false;
            }
            if (stageT >= 5.10f) {
                enterStage(5, "Transit to South Climbing & Cars Boulevard");
            }
        } else if (sbState.actionStage == 5) {
            // Pass cleanly through the 8.2m open gap West of the Lancia Stratos (x = 3.6, z = 13.4) onto South Action Boulevard!
            f32 dist = steerToPoint(3.6f, 13.4f, true);
            aimCamYawRad(glm::radians(32.0f), 0.14f, 3.2f);
            if (dist < 1.35f || pz >= 12.6f) {
                enterStage(6, "Sprint into 1.56m Glowing Cyber Mantle Wall");
            }
        } else if (sbState.actionStage == 6) {
            // STAGE 3A: Sprint straight into the 1.56m Cyber Mantle Wall at (16.0, 13.4) -> autonomous 2-Hand 6-DOF Ledge Mantle!
            steerToPoint(19.0f, 13.4f, true);
            aimCamYawRad(glm::radians(56.0f), 0.14f, 3.0f);
            if (py > 1.35f && px > 16.35f && telNow.parkourMode.empty()) {
                sbState.mantleReached = true;
                enterStage(7, "Climb 2.18m Physical Vertical Neon Ladder to 3.74m Skydeck");
            }
        } else if (sbState.actionStage == 7) {
            // STAGE 3B: Run straight into the x = 20.2 Vertical Neon Ladder -> hand-over-hand 7-rung climb to y = 3.74m Skydeck!
            steerToPoint(23.5f, 13.4f, false);
            aimCamYawRad(glm::radians(42.0f), 0.14f, 2.8f);
            if (py > 3.45f && px > 20.55f && telNow.parkourMode.empty()) {
                sbState.ladderReached = true;
                enterStage(8, "3.74m Skydeck Sprint -> Ballistic Drop -> Shoulder Parkour Roll");
            }
        } else if (sbState.actionStage == 8) {
            // STAGE 3C: Sprint off the 3.74m Emerald Sky Overlook Deck -> Ballistic Drop -> Automatic Shoulder Parkour Roll!
            steerToPoint(29.5f, 13.4f, true);
            aimCamYawRad(glm::radians(48.0f), 0.14f, 2.8f);
            if (telNow.parkourMode == "roll") sbState.rollReached = true;
            if (py < 0.25f && px > 27.6f && telNow.parkourMode.empty()) {
                enterStage(9, "Lotus Seven S2 Car Hood 1-Hand Speed-Vault");
            }
        } else if (sbState.actionStage == 9) {
            // STAGE 4A: Sprint straight at the parked scarlet Lotus Seven S2 (32.0, 13.4) -> 1-Hand Flat-Palm Bonnet Speed-Vault!
            steerToPoint(36.5f, 13.4f, true);
            aimCamYawRad(glm::radians(40.0f), 0.14f, 2.8f);
            if (px > 34.0f && telNow.parkourMode.empty()) {
                sbState.carVaultCleared = true;
                enterStage(10, "Crosswalk & Live Moving 1969 Dodge Charger Impact -> 0.0N Ragdoll -> Get-Up!");
            }
        } else if (sbState.actionStage == 10) {
            // STAGE 4B: Step onto Amber Impact Crosswalk (37.4, 13.15), launch live 1969 Dodge Charger R/T -> Euphoria Ragdoll -> Floor-Push Get-Up!
            inp.launchChargerCar = true;
            if (charCtrl.isActionCarHitDone()) {
                sbState.carImpactDone = true;
            }
            if (!sbState.carImpactDone && !telNow.isKo && !telNow.isGetup) {
                f32 dist = steerToPoint(37.4f, 13.15f, true, 1.10f);
                if (dist < 0.65f) {
                    inp.moveForward = 0.0f;
                    inp.moveRight   = 0.0f;
                    inp.sprint      = false;
                }
                // Dramatic 3/4 side-front framing looking East-South-East down the boulevard at the oncoming twin headlights & Charger!
                aimCamYawRad(glm::radians(122.0f), 0.14f, 3.2f);
            } else {
                // Hold crisp wide framing on the 0.0N Euphoria Ragdoll tumble, stopped Charger & 6-DOF Floor-Push Get-Up!
                aimCamYawRad(glm::radians(134.0f), 0.10f, 2.0f);
                if (telNow.getupDone && !telNow.isKo && !telNow.isGetup) {
                    sbState.getupCompleted = true;
                    if (sbState.actionDoneFrame == 0) {
                        sbState.actionDoneFrame = f;
                        AETHER_INFO("ActionShowcase", "f=%u (t=%.2fs): COMPLETE! Recovered to Alive Idle beside stopped 1969 Dodge Charger!", f, t);
                    }
                }
            }
        }
        return;
    }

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
    st.maxShotsFired = std::max(st.maxShotsFired, tel.weaponShotsFired);
    st.maxClimbY    = std::max(st.maxClimbY, charCtrl.position.y);
    st.colSnapshot  = charCtrl.collisionDebugger();
    if (charCtrl.isActionCarHitDone()) st.carImpactDone = true;
    if (tel.getupDone && st.carImpactDone) st.getupCompleted = true;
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
    const bool pass = st.ultimateMegaMode
        ? (st.maxFractures == 0 && st.megaEmotesDone && st.megaFlipsDone &&
           st.tactTerminalDone && st.tactLootDone && st.tactInspectDone && st.tactReloadDone &&
           st.tactCrouchShootDone && st.tactCoverDone && st.tactHighPeekDone && st.megaDiveShootDone &&
           st.megaBoxingDone && st.megaSpinKickDone && st.tactMeleeDone &&
           st.tactCarEntered && st.tactCarDriven && st.tactCarExited &&
           st.mantleReached && st.ladderReached && st.carVaultCleared &&
           st.megaWallRunDone && st.megaLedgeHangDone && st.megaZiplineDone && st.megaRopeSwingDone &&
           st.carImpactDone && st.getupCompleted && st.megaFinaleDone && st.maxShotsFired >= 10)
        : (st.tacticalDemoMode
            ? (st.koFrames == 0 && st.maxFractures == 0 && st.tactTerminalDone && st.tactLootDone &&
               st.tactInspectDone && st.tactReloadDone && st.tactCrouchShootDone && st.tactCoverDone &&
               st.tactHighPeekDone && st.tactMeleeDone && st.tactCarEntered && st.tactCarDriven &&
               st.tactCarExited && st.maxShotsFired >= 10)
            : (st.actionDemoMode
                ? (st.circleDoneFrame > 0 && st.maxShotsFired >= 6 && st.mantleReached && st.ladderReached &&
                   st.carVaultCleared && st.carImpactDone && st.getupCompleted && st.maxFractures == 0)
                : (st.gauntletMode
                    ? (st.koFrames == 0 && st.maxFractures == 0 && st.jumpsTriggered == st.totalJumpTargets &&
                       st.slidesTriggered == st.totalSlideTargets && st.maxX >= st.goalFinishX)
                    : (st.koFrames == 0 && st.maxFractures == 0 && st.circleDoneFrame > 0 && st.hurdleJumped && st.portalSlid && st.vaultJumped))));

    AETHER_INFO("CourseScorecard", "=================================================================");
    AETHER_INFO("CourseScorecard", "  SANDBOX COURSE SCORECARD [%s] | %u frames (%.2fs sim) in %.1f ms (%.0f sim FPS, %.1fx realtime)",
                pass ? "PASS" : "CHECK", frames, simSec, wallMs, simFps, rtFactor);
    if (st.ultimateMegaMode) {
        AETHER_INFO("CourseScorecard", "  ACT 1-2: Emotes=%s | Flips=%s | Term=%s | Loot=%s | Insp=%s | Reload=%s | Shots=%d | Cover=%s/%s | Dive=%s",
                    st.megaEmotesDone ? "YES" : "NO", st.megaFlipsDone ? "YES" : "NO",
                    st.tactTerminalDone ? "YES" : "NO", st.tactLootDone ? "YES" : "NO",
                    st.tactInspectDone ? "YES" : "NO", st.tactReloadDone ? "YES" : "NO",
                    st.maxShotsFired, st.tactCoverDone ? "YES" : "NO", st.tactHighPeekDone ? "YES" : "NO",
                    st.megaDiveShootDone ? "YES" : "NO");
        AETHER_INFO("CourseScorecard", "  ACT 3-5: Box=%s | SpinKick=%s | Smash=%s | Car=%s/%.1fm/%s | Mantle=%s | Ladder=%s(%.2fm) | SevenVault=%s",
                    st.megaBoxingDone ? "YES" : "NO", st.megaSpinKickDone ? "YES" : "NO", st.tactMeleeDone ? "YES" : "NO",
                    st.tactCarEntered ? "YES" : "NO", st.tactCarDriveDistM, st.tactCarExited ? "YES" : "NO",
                    st.mantleReached ? "YES" : "NO", st.ladderReached ? "YES" : "NO", st.maxClimbY,
                    st.carVaultCleared ? "YES" : "NO");
        AETHER_INFO("CourseScorecard", "  ACT 6  : WallRun=%s | LedgeHang=%s | Zipline=%s | RopeSwing=%s | ChargerHit=%s | GetUp=%s | Finale=%s(f=%u)",
                    st.megaWallRunDone ? "YES" : "NO", st.megaLedgeHangDone ? "YES" : "NO",
                    st.megaZiplineDone ? "YES" : "NO", st.megaRopeSwingDone ? "YES" : "NO",
                    st.carImpactDone ? "YES" : "NO", st.getupCompleted ? "YES" : "NO",
                    st.megaFinaleDone ? "YES" : "NO", st.actionDoneFrame);
    } else if (st.tacticalDemoMode) {
        AETHER_INFO("CourseScorecard", "  TACTICAL OPEN-WORLD: Term=%s | Loot=%s | Insp=%s | Reload=%s | Shots=%d | CrouchShoot=%s(minHead=%.2fm)",
                    st.tactTerminalDone ? "YES" : "NO", st.tactLootDone ? "YES" : "NO",
                    st.tactInspectDone ? "YES" : "NO", st.tactReloadDone ? "YES" : "NO",
                    st.maxShotsFired, st.tactCrouchShootDone ? "YES" : "NO",
                    (st.tactCrouchMinHeadY < 9.0f ? st.tactCrouchMinHeadY : 0.0f));
        AETHER_INFO("CourseScorecard", "  COVER / MELEE / CAR: LowCover=%s(minHead=%.2fm) | HighPeek=%s | Melee=%s | ChargerIn=%s | Drive=%.1fm | Out=%s(f=%u)",
                    st.tactCoverDone ? "YES" : "NO", (st.tactCoverMinHeadY < 9.0f ? st.tactCoverMinHeadY : 0.0f),
                    st.tactHighPeekDone ? "YES" : "NO", st.tactMeleeDone ? "YES" : "NO",
                    st.tactCarEntered ? "YES" : "NO", st.tactCarDriveDistM,
                    st.tactCarExited ? "YES" : "NO", st.actionDoneFrame);
    } else if (st.actionDemoMode) {
        AETHER_INFO("CourseScorecard", "  ACTION MEGA: Circle=%.0fdeg(f=%u) | MK18 Shots=%d | Mantle=%s | Ladder=%s(maxY=%.2fm) | Roll=%s | CarVault=%s | ChargerHit=%s | GetUp=%s(f=%u)",
                    glm::degrees(st.circleAngleAcc), st.circleDoneFrame, st.maxShotsFired,
                    st.mantleReached ? "YES" : "NO", st.ladderReached ? "YES" : "NO", st.maxClimbY,
                    st.rollReached ? "YES" : "NO", st.carVaultCleared ? "YES" : "NO",
                    st.carImpactDone ? "YES" : "NO", st.getupCompleted ? "YES" : "NO", st.actionDoneFrame);
    } else if (st.gauntletMode) {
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
    if (st.colSnapshot.totalFrames > 0) {
        st.colSnapshot.printSummary();
    }
}

} // namespace aether
