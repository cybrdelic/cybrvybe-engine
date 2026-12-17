#include "core/engine_config.hpp"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace aether {

namespace {

bool readRawEnv(const char* name, std::string& out) {
    if (!name || !name[0]) return false;
#ifdef _WIN32
    char* buf = nullptr;
    std::size_t len = 0;
    if (_dupenv_s(&buf, &len, name) == 0 && buf != nullptr) {
        out.assign(buf);
        std::free(buf);
        return true;
    }
    return false;
#else
    const char* val = std::getenv(name);
    if (!val) return false;
    out.assign(val);
    return true;
#endif
}

EngineConfig parseEngineConfig() {
    EngineConfig cfg{};

    // Session
    cfg.session.agentSession    = envFlagSet("CYBRVYBE_AGENT_SESSION");
    cfg.session.liveCheck       = envFlagSet("CYBRVYBE_LIVE_CHECK");
    cfg.session.priorityCheck   = envFlagSet("CYBRVYBE_PRIORITY_CHECK");
    cfg.session.renderCheck     = envFlagSet("CYBRVYBE_RENDER_CHECK");
    cfg.session.sharedCheck     = envFlagSet("CYBRVYBE_SHARED_CHECK");
    cfg.session.checkStudy      = envFlagSet("CYBRVYBE_CHECK_STUDY");
    cfg.session.desktopRequest  = envFlagSet("CYBRVYBE_DESKTOP_REQUEST") || envFlagSet("CODEX_THREAD_ID");
    cfg.session.profile         = cfg.session.agentSession && envFlagSet("CYBRVYBE_PROFILE");
    cfg.session.baseline        = cfg.session.profile && envFlagSet("CYBRVYBE_BASELINE");
    cfg.session.renderReference = envFlagSet("CYBRVYBE_RENDER_REFERENCE");

    // GPU
    cfg.gpu.disableSer            = envFlagSet("AETHER_DISABLE_NV_SER");
    cfg.gpu.disablePackedVb       = envFlagSet("AETHER_DISABLE_PACKED_VB");
    cfg.gpu.disableCpuVertCompact = envFlagSet("AETHER_DISABLE_CPU_VERT_COMPACT");
    cfg.gpu.disableRuntimeBc      = envFlagSet("AETHER_DISABLE_RUNTIME_BC");
    cfg.gpu.cpuDeform             = envFlagSet("CYBRVYBE_CPU_DEFORM");
    cfg.gpu.verifyDeform          = envFlagSet("CYBRVYBE_VERIFY_DEFORM");
    cfg.gpu.freshPipelines        = envFlagSet("CYBRVYBE_FRESH_PIPELINES");
    cfg.gpu.legacyPipelines       = envFlagSet("CYBRVYBE_LEGACY_PIPELINES");
    cfg.gpu.disablePipelining     = envFlagSet("CYBRVYBE_DISABLE_PIPELINING");
    cfg.gpu.disablePacedFg        = envFlagSet("CYBRVYBE_DISABLE_PACED_FG");
    cfg.gpu.captureHud            = cfg.session.agentSession && envFlagSet("CYBRVYBE_CAPTURE_HUD");
    cfg.gpu.matchDesktop          = cfg.session.agentSession && envFlagSet("IV_MATCH_DESKTOP");
    cfg.gpu.shortRefits           = envFlagSet("IV_SHORT_REFITS");
    if (cfg.session.agentSession && envFlagSet("IV_STORM_REFITS")) {
        cfg.gpu.stormRefits = static_cast<u32>(std::clamp(envInt("IV_STORM_REFITS", 5), 0, 128));
    }
    cfg.gpu.fixedGeometry  = envFlagSet("IV_FIXED_GEOMETRY");
    cfg.gpu.streamGeometry = envFlagSet("IV_STREAM_GEOMETRY");
    cfg.gpu.eagerGeometry  = envFlagSet("IV_EAGER_GEOMETRY");
    cfg.gpu.combinedWetGi  = envFlagSet("IV_COMBINED_WET_GI");
    cfg.gpu.serialImport   = envFlagSet("CYBRVYBE_SERIAL_IMPORT");

    // World
    cfg.world.enableEastBlock   = envFlagSet("IV_ENABLE_EAST_BLOCK") && !envFlagSet("IV_DISABLE_EAST_BLOCK");
    cfg.world.rawBlock          = envFlagSet("IV_RAW_BLOCK");
    cfg.world.westInterior      = envFlagSet("IV_WEST_INTERIOR");
    cfg.world.autoWeather       = envFlagSet("IV_AUTO_WEATHER");
    cfg.world.forceStorm        = cfg.session.agentSession && envFlagSet("IV_FORCE_STORM");
    cfg.world.residualWet       = cfg.session.agentSession && envFlagSet("IV_RESIDUAL_WET");
    cfg.world.weatherTest       = envFlagSet("IV_WEATHER_TEST");
    cfg.world.cpuRain           = envFlagSet("IV_CPU_RAIN");
    cfg.world.baselineSky       = envFlagSet("CYBR_ISLA_BASELINE_SKY");
    cfg.world.disableNavigation = envFlagSet("CYBRVYBE_DISABLE_NAVIGATION");
    cfg.world.navigationPreview = envFlagSet("CYBRVYBE_NAVIGATION_PREVIEW");
    cfg.world.disableStandby    = envFlagSet("CYBRVYBE_DISABLE_STANDBY");
    cfg.world.muteAudio         = envFlagSet("AETHER_MUTE_AUDIO") || cfg.session.agentSession || cfg.session.liveCheck;
    cfg.world.legacyVehicles    = envFlagSet("IV_LEGACY_VEHICLES");
    cfg.world.lowPolyVehicles   = envFlagSet("IV_LOW_POLY_VEHICLES");
    cfg.world.characterGltf     = envString("AETHER_CHARACTER_GLTF");

    // Physics
    cfg.physics.linearDebris   = envFlagSet("IV_LINEAR_DEBRIS");
    cfg.physics.checkDebris    = envFlagSet("IV_CHECK_DEBRIS");
    cfg.physics.serialPanels   = envFlagSet("IV_SERIAL_PANELS");
    cfg.physics.cpuPanels      = envFlagSet("IV_CPU_PANELS");
    cfg.physics.serialTraffic  = envFlagSet("IV_SERIAL_TRAFFIC");
    cfg.physics.linearLongRays = envFlagSet("IV_LINEAR_LONG_RAYS");
    cfg.physics.checkAreaTree  = envFlagSet("IV_CHECK_AREA_TREE");
    cfg.physics.boxSweep       = envFlagSet("IV_BOX_SWEEP");
    cfg.physics.checkSweep     = envFlagSet("IV_CHECK_SWEEP");
    cfg.physics.collisionAudit = envFlagSet("CYBR_COLLISION_AUDIT");

    // Test Harness
    cfg.test.checkWalk     = envFlagSet("CYBRVYBE_CHECK_WALK");
    cfg.test.checkActions  = envFlagSet("CYBRVYBE_CHECK_ACTIONS");
    cfg.test.checkCamera   = envFlagSet("CYBRVYBE_CHECK_CAMERA");
    cfg.test.checkMomentum = envFlagSet("CYBRVYBE_CHECK_MOMENTUM");
    cfg.test.checkResident = envFlagSet("IV_CHECK_RESIDENT");
    cfg.test.testDrive     = envFlagSet("CYBR_TEST_DRIVE");
    cfg.test.testWeapon    = envInt("CYBR_TEST_WEAPON", 0);
    cfg.test.testAdsFp     = envFlagSet("CYBR_TEST_ADS_FP");
    cfg.test.testG33       = envFlagSet("CYBR_TEST_G33");
    cfg.test.testCockpit   = envFlagSet("CYBR_TEST_COCKPIT");
    cfg.test.testDrift     = envFlagSet("CYBR_TEST_DRIFT");
    cfg.test.testFireFrame = envInt("CYBR_TEST_FIRE_FRAME", -1);
    cfg.test.testOpenDoors = envFlagSet("CYBR_TEST_OPEN_DOORS");
    cfg.test.lampView      = envFlagSet("IV_LAMP_VIEW");
    cfg.test.lampOpposite  = envFlagSet("IV_LAMP_OPPOSITE");
    cfg.test.lampFront     = envFlagSet("IV_LAMP_FRONT");
    cfg.test.lampStop      = envFlagSet("IV_LAMP_STOP");
    cfg.test.panelOrbit    = envFlagSet("IV_PANEL_ORBIT");
    cfg.test.panelTemporal = envFlagSet("IV_PANEL_TEMPORAL");
    cfg.test.poseView      = envFlagSet("IV_POSE_VIEW");
    cfg.test.sideView      = envFlagSet("IV_SIDE_VIEW");
    cfg.test.contactImages = envFlagSet("IV_CONTACT_IMAGES");
    cfg.test.kinoShot      = envString("CYBR_KINO_SHOT");
    cfg.test.videoSeqDir   = envString("CYBR_VIDEO_SEQ_DIR");
    cfg.test.videoStart    = envInt("CYBR_VIDEO_START", 0);
    cfg.test.videoStep     = std::max(1, envInt("CYBR_VIDEO_STEP", 1));

    // Diagnostics
    cfg.diag.spikeWatchdog         = !envFlagSet("CYBRVYBE_DISABLE_SPIKE_WATCHDOG");
    cfg.diag.spikeFrameThresholdMs = envFloat("CYBRVYBE_SPIKE_FRAME_MS", 22.0f);
    cfg.diag.spikeStageThresholdMs = envFloat("CYBRVYBE_SPIKE_STAGE_MS", 6.0f);

    return cfg;
}

EngineConfig& mutableConfig() {
    static EngineConfig s_cfg = parseEngineConfig();
    return s_cfg;
}

std::mutex& envCacheMutex() {
    static std::mutex m;
    return m;
}
std::unordered_map<std::string, std::unique_ptr<std::string>>& envCacheMap() {
    static std::unordered_map<std::string, std::unique_ptr<std::string>> cache;
    return cache;
}

} // namespace

bool envPresent(const char* name) {
    return envCStr(name) != nullptr;
}

const char* envCStr(const char* name) {
    if (!name || !name[0]) return nullptr;
    std::lock_guard<std::mutex> lock(envCacheMutex());
    auto& cache = envCacheMap();
    auto it = cache.find(name);
    if (it != cache.end()) {
        return it->second ? it->second->c_str() : nullptr;
    }
    std::string val;
    if (readRawEnv(name, val)) {
        auto ptr = std::make_unique<std::string>(std::move(val));
        const char* raw = ptr->c_str();
        cache.emplace(name, std::move(ptr));
        return raw;
    }
    cache.emplace(name, nullptr);
    return nullptr;
}

bool envFlagSet(const char* name) {
    std::string val;
    if (!readRawEnv(name, val)) return false;
    return !val.empty() && val != "0";
}

std::string envString(const char* name, const char* fallback) {
    std::string val;
    if (!readRawEnv(name, val)) return fallback ? std::string(fallback) : std::string();
    return val;
}

int envInt(const char* name, int fallback) {
    std::string val;
    if (!readRawEnv(name, val) || val.empty()) return fallback;
    char* end = nullptr;
    const long parsed = std::strtol(val.c_str(), &end, 10);
    return (end && end != val.c_str()) ? static_cast<int>(parsed) : fallback;
}

float envFloat(const char* name, float fallback) {
    std::string val;
    if (!readRawEnv(name, val) || val.empty()) return fallback;
    char* end = nullptr;
    const float parsed = std::strtof(val.c_str(), &end);
    return (end && end != val.c_str()) ? parsed : fallback;
}

const EngineConfig& engineConfig() {
    return mutableConfig();
}

void reloadEngineConfig() {
    {
        std::lock_guard<std::mutex> lock(envCacheMutex());
        envCacheMap().clear();
    }
    mutableConfig() = parseEngineConfig();
}

} // namespace aether
