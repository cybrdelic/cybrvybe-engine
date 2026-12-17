#pragma once

#include "core/types.hpp"
#include <string>

namespace aether {

// Safe, warning-free environment variable helpers (replaces raw std::getenv / MSVC C4996).
bool envPresent(const char* name);
bool envFlagSet(const char* name);
const char* envCStr(const char* name);
std::string envString(const char* name, const char* fallback = "");
int envInt(const char* name, int fallback = 0);
float envFloat(const char* name, float fallback = 0.0f);

// Single centralized, read-once engine configuration parsed from process environment.
// Eliminates 150+ scattered std::getenv() calls across rendering, physics, gameplay & scenes.
struct EngineConfig {
    struct Session {
        bool agentSession = false;
        bool liveCheck = false;
        bool priorityCheck = false;
        bool renderCheck = false;
        bool sharedCheck = false;
        bool checkStudy = false;
        bool desktopRequest = false;
        bool profile = false;
        bool baseline = false;
        bool renderReference = false;
    } session;

    struct Gpu {
        bool disableSer = false;
        bool disablePackedVb = false;
        bool disableCpuVertCompact = false;
        bool disableRuntimeBc = false;
        bool cpuDeform = false;
        bool verifyDeform = false;
        bool freshPipelines = false;
        bool legacyPipelines = false;
        bool disablePipelining = false;
        bool disablePacedFg = false;
        bool captureHud = false;
        bool matchDesktop = false;
        bool shortRefits = false;
        u32 stormRefits = 5u;
        bool fixedGeometry = false;
        bool streamGeometry = false;
        bool eagerGeometry = false;
        bool combinedWetGi = false;
        bool serialImport = false;
    } gpu;

    struct World {
        bool enableEastBlock = false;
        bool rawBlock = false;
        bool westInterior = false;
        bool autoWeather = false;
        bool forceStorm = false;
        bool residualWet = false;
        bool weatherTest = false;
        bool cpuRain = false;
        bool baselineSky = false;
        bool disableNavigation = false;
        bool navigationPreview = false;
        bool disableStandby = false;
        bool muteAudio = false;
        bool legacyVehicles = false;
        bool lowPolyVehicles = false;
        std::string characterGltf;
    } world;

    struct Physics {
        bool linearDebris = false;
        bool checkDebris = false;
        bool serialPanels = false;
        bool cpuPanels = false;
        bool serialTraffic = false;
        bool linearLongRays = false;
        bool checkAreaTree = false;
        bool boxSweep = false;
        bool checkSweep = false;
        bool collisionAudit = false;
    } physics;

    struct TestHarness {
        bool checkWalk = false;
        bool checkActions = false;
        bool checkCamera = false;
        bool checkMomentum = false;
        bool checkResident = false;
        bool testDrive = false;
        int testWeapon = 0;
        bool testAdsFp = false;
        bool testG33 = false;
        bool testCockpit = false;
        bool testDrift = false;
        int testFireFrame = -1;
        bool testOpenDoors = false;
        bool lampView = false;
        bool lampOpposite = false;
        bool lampFront = false;
        bool lampStop = false;
        bool panelOrbit = false;
        bool panelTemporal = false;
        bool poseView = false;
        bool sideView = false;
        bool contactImages = false;
        std::string kinoShot;
        std::string videoSeqDir;
        int videoStart = 0;
        int videoStep = 1;
    } test;

    struct Diagnostics {
        bool spikeWatchdog = true;
        f32 spikeFrameThresholdMs = 22.0f;
        f32 spikeStageThresholdMs = 6.0f;
    } diag;
};

// Returns the process-wide EngineConfig (initialized once on first call).
const EngineConfig& engineConfig();
// Re-reads environment variables (useful in unit tests).
void reloadEngineConfig();

} // namespace aether
