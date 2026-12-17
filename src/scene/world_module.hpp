#pragma once

#include "core/types.hpp"
#include <glm/glm.hpp>
#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

struct GLFWwindow;

namespace aether {

class Scene;
class PhysicsWorld;
class VehicleManager;
class BlueprintRegistry;
class Renderer;
struct RendererSettings;
class PhysicalCamera;
class GameplayController;
class SceneModifiers;
struct AssetCatalogEntry;
enum class ShowcaseSceneId : u32;

// Declarative world capability flags replacing hardcoded ShowcaseSceneId checks across engine systems.
struct WorldProfile {
    std::string id;
    std::string displayName;
    std::string saveSubdir;

    bool isOpenWorld = false;             // Full 3P/1P locomotion, vehicles, weapon wheel, GPU deform, spawn fallback
    bool fullBodyFirstPerson = false;     // Hide only head/hair in 1P while keeping full body visible
    bool hasStreetNpcsAndTraffic = false; // Ambient pedestrians, street traffic, courier jobs, radar/map, props
    bool hasCoastalAtmosphere = false;    // Coastal rain-field, ocean atmosphere, sea-breeze weather hooks
    bool hasStreetClusters = false;       // Spatial 32m cluster splitting for wide street/roof static meshes
    bool skipFoliagePhysicsBvh = false;   // Skip pass-through forest canopy boughs prior to physics BVH insertion
    bool useStagedBreezeFlush = false;    // Staged TLAS/BLAS flush for dense instanced forest wind
    bool useDiskBvhCache = false;         // Persist/load disk BVH cache for massive static city geometry
    bool enableFallRescue = false;        // Rescue player if falling below world floor threshold
    f32  fallRescueLevel = -8.0f;
    bool keepVfxResident = false;         // Keep ballistic/muzzle VFX meshes resident in TLAS
    bool useProxyCollapseSlab = true;     // Allow synthetic collapse slab proxy when no geometry hidden
    bool enableHairOceanWind = false;     // Apply advecting sea-breeze wind field to avatar hair
    bool hasOutdoorFootsteps = false;     // Enable dynamic outdoor terrain/water splash footsteps
    bool useAlternateFirearms = false;    // Load additional open-world firearm variants
    bool allowStudioAutoReload = false;   // Expose live auto-reload toggle in Studio UI
    u32  dryRefitBudget = 128u;           // Dry TLAS refit count before periodic rebuild
};

// Generic parametric road centerline/slope curve for traffic & pedestrian lanes.
struct RoadCorridor {
    std::function<f32(f32)> centerZ;
    std::function<f32(f32)> slopeDZDX;
    f32 laneHalfOffset = 2.22f;
    bool valid() const { return static_cast<bool>(centerZ) && static_cast<bool>(slopeDZDX); }
};

struct WorldVehicleSpawn {
    u32 profileIndex = 0u;
    glm::vec3 position{0.0f};
    f32 yawRad = 0.0f;
};

struct WorldWaypoint {
    std::string label;
    f32 x = 0.0f;
    f32 z = 0.0f;
};

struct WorldMapLabel {
    std::string text;
    f32 x = 0.0f;
    f32 z = 0.0f;
    bool bold = false;
};

struct WorldLiveTickResult {
    bool wakeFromStandby = false;
    bool triggerCapture = false;
    bool breakForStandbyTransfer = false;
    bool breakAndExit = false;
    bool continueParked = false;
};

// Optional live-session / asset-watch / standby-host interface implemented by worlds with desktop live reload.
class IWorldLiveHost {
public:
    virtual ~IWorldLiveHost() = default;

    // Early CLI utility commands (e.g. world cook/prime/status/reload/upgrade); returns exit code if handled.
    virtual std::optional<int> handleSpecialCli(int argc, char** argv, bool agentShell) {
        (void)argc; (void)argv; (void)agentShell; return std::nullopt;
    }
    virtual void onBeforeOfflineRender(bool daemonMode, bool privateSession, bool agentShell) {
        (void)daemonMode; (void)privateSession; (void)agentShell;
    }
    virtual void startPrivateRenderWatch(bool needed) { (void)needed; }
    virtual void stopPrivateRenderWatch() {}

    // Interactive Studio session attach / standby / navigation preview hooks
    virtual bool prepareInteractiveSession(int argc, char** argv, bool allowLive, bool liveCheck,
                                           bool agentShell, bool& resumeHost, bool& preload,
                                           bool& showAvatar, int& outExitCode) {
        (void)argc; (void)argv; (void)allowLive; (void)liveCheck; (void)agentShell;
        (void)resumeHost; (void)preload; (void)showAvatar; (void)outExitCode;
        return true;
    }
    virtual bool isWatchEnabled() const { return false; }
    virtual bool isChanging() const { return false; }
    virtual bool isFastStreetEnabled() const { return false; }
    virtual std::string watchRootString() const { return {}; }
    virtual bool wantsEarlyAsyncLoad(bool gltfEmpty) const { (void)gltfEmpty; return false; }

    virtual bool shouldStartHiddenForNavigationPreview(bool preload, bool exitAfterFrames, bool liveCheck,
                                                       bool resumeHost, int initialCamPreset) const {
        (void)preload; (void)exitAfterFrames; (void)liveCheck; (void)resumeHost; (void)initialCamPreset;
        return false;
    }
    virtual void prepareNavigationPreview(GLFWwindow* window, u32 width, u32 height,
                                          bool preload, bool exitAfterFrames, bool liveCheck,
                                          bool resumeHost, int initialCamPreset) {
        (void)window; (void)width; (void)height; (void)preload;
        (void)exitAfterFrames; (void)liveCheck; (void)resumeHost; (void)initialCamPreset;
    }
    virtual bool isNavigationPreviewActive() const { return false; }
    virtual void finishNavigationPreview(GLFWwindow* window, PhysicalCamera& camera, bool& showAvatar) {
        (void)window; (void)camera; (void)showAvatar;
    }
    virtual bool restoreInitialCameraView(PhysicalCamera& camera, GameplayController& controller,
                                          u32 width, u32 height, bool resumeHost) {
        (void)camera; (void)controller; (void)width; (void)height; (void)resumeHost;
        return false;
    }
    virtual void initLiveLoop(bool liveCheck, bool priorityCheck, u32 exitAfterFrames, bool agentSessionEnv) {
        (void)liveCheck; (void)priorityCheck; (void)exitAfterFrames; (void)agentSessionEnv;
    }
    virtual bool hasPendingPlayerRestore() const { return false; }
    virtual void applyPendingPlayerRestorePreEnter(GameplayController& controller) { (void)controller; }
    virtual void applyPendingPlayerRestorePostEnter(Scene& scene, GameplayController& controller) {
        (void)scene; (void)controller;
    }
    virtual std::optional<std::chrono::steady_clock::time_point> consumeRestoredStandbyExpiry() { return std::nullopt; }
    virtual bool shouldInterceptCloseForStandby(GLFWwindow* window, bool activeWorld, bool firstPresented,
                                                bool parked, bool liveCheck, bool upgradePending,
                                                u32 exitAfterFrames, const Scene& scene,
                                                const GameplayController& controller, int liveCapture) {
        (void)window; (void)activeWorld; (void)firstPresented; (void)parked; (void)liveCheck;
        (void)upgradePending; (void)exitAfterFrames; (void)scene; (void)controller; (void)liveCapture;
        return false;
    }
    virtual void syncActiveWorldState(bool activeWorld, bool liveCheck, int& liveCapture) {
        (void)activeWorld; (void)liveCheck; (void)liveCapture;
    }
    virtual WorldLiveTickResult tickLiveSession(GLFWwindow* window, Renderer& renderer, Scene& scene,
                                                PhysicalCamera& camera, GameplayController& controller,
                                                bool& parked, bool& preload, bool liveCheck,
                                                bool priorityCheck, bool firstPresented,
                                                bool& upgradePending,
                                                std::chrono::steady_clock::time_point& expires) {
        (void)window; (void)renderer; (void)scene; (void)camera; (void)controller;
        (void)parked; (void)preload; (void)liveCheck; (void)priorityCheck;
        (void)firstPresented; (void)upgradePending; (void)expires;
        return {};
    }
    virtual bool pollAndReload(GLFWwindow* window, Renderer& renderer, Scene& scene,
                               PhysicsWorld& physics, PhysicalCamera& camera,
                               GameplayController& controller, SceneModifiers& modifiers,
                               bool liveCheck, u32 exitAfterFrames, int fbW, int fbH,
                               const std::function<void(const std::string&, std::function<void()>)>& runWithSplash) {
        (void)window; (void)renderer; (void)scene; (void)physics; (void)camera;
        (void)controller; (void)modifiers; (void)liveCheck; (void)exitAfterFrames;
        (void)fbW; (void)fbH; (void)runWithSplash;
        return false;
    }
    virtual void onBeforeShaderReload() {}
    virtual void onFirstFramePresented() {}
    virtual std::filesystem::path liveCaptureOutputPath(bool liveCheck, bool agentSessionEnv) const {
        (void)liveCheck; (void)agentSessionEnv; return std::filesystem::current_path() / "live-session.png";
    }
    virtual bool tryUpgradeTransfer(GLFWwindow* window, const PhysicalCamera& camera,
                                    const GameplayController& controller, const RendererSettings& settings,
                                    int fbW, int fbH) {
        (void)window; (void)camera; (void)controller; (void)settings; (void)fbW; (void)fbH;
        return false;
    }
    virtual bool handlePostStudioStandbyLoop() { return false; }

    // Optional Studio UI extension widgets (Auto-reload toggle, GPU agent status monitor)
    virtual void drawStudioSceneHeaderControls(bool shortPanel) { (void)shortPanel; }
    virtual void drawStudioSceneStatusControls(Renderer& renderer) { (void)renderer; }
};

// Plugin contract for any real-time CYBRVYBE world (open-world biomes, cities, interiors).
class IWorldModule {
public:
    virtual ~IWorldModule() = default;

    virtual ShowcaseSceneId id() const = 0;
    virtual const WorldProfile& profile() const = 0;
    virtual std::vector<std::string_view> cliAliases() const = 0;
    virtual void load(Scene& scene) = 0;
    virtual void shutdown() {}

    // Optional per-world physics/weather/gameplay hooks (default no-op for minimal worlds)
    virtual bool isCoastalStudy(const Scene& scene) const { (void)scene; return false; }
    virtual bool isWeatherEnabled() const { return false; }
    virtual bool sampleWaterHeight(f32 x, f32 zWorld, f32& outWaterY, f32& outDist) const {
        (void)x; (void)zWorld; (void)outWaterY; (void)outDist; return false;
    }
    virtual const RoadCorridor* roadCorridor() const { return nullptr; }
    virtual void buildStructuralBlueprints(BlueprintRegistry& reg) const { (void)reg; }
    virtual void populateVehicles(VehicleManager& mgr, Scene& scene, const PhysicsWorld& physics) const {
        (void)mgr; (void)scene; (void)physics;
    }
    virtual std::vector<WorldWaypoint> mapWaypoints() const { return {}; }
    virtual std::vector<WorldMapLabel> mapLabels() const { return {}; }
    virtual std::filesystem::path resolveWorldAsset(std::string_view logicalRelPath) const {
        (void)logicalRelPath; return {};
    }
    virtual void registerCatalogEntries(std::vector<AssetCatalogEntry>& out) const {
        (void)out;
    }
    virtual IWorldLiveHost* liveHost() { return nullptr; }

    // Per-frame runtime, HUD, input & daemon hooks
    virtual bool onTick(Scene& scene, const glm::vec3& eyePos, const glm::vec3& eyeFwd,
                        f32 dt, f32 totalTime, bool audioAllowed) {
        (void)scene; (void)eyePos; (void)eyeFwd; (void)dt; (void)totalTime; (void)audioAllowed;
        return false;
    }
    virtual void onHudDraw(const glm::vec3& eyePos, const glm::vec3& eyeFwd) {
        (void)eyePos; (void)eyeFwd;
    }
    virtual bool onKeyToggle(Scene& scene, int glfwKey, bool inVehicle, std::string& outNotice, bool& outRequestSync) {
        (void)scene; (void)glfwKey; (void)inVehicle; (void)outNotice; (void)outRequestSync;
        return false;
    }
    virtual bool onDaemonCommand(Scene& scene, std::string_view cmd, std::string_view args, std::string& outReply) {
        (void)scene; (void)cmd; (void)args; (void)outReply;
        return false;
    }
};

// Global registry allowing external world repositories to self-register at startup.
class WorldRegistry {
public:
    static WorldRegistry& instance() {
        static WorldRegistry reg;
        return reg;
    }

    void registerModule(std::unique_ptr<IWorldModule> mod) {
        if (!mod) return;
        const ShowcaseSceneId mid = mod->id();
        for (auto& existing : m_modules) {
            if (existing->id() == mid) {
                existing = std::move(mod);
                return;
            }
        }
        m_modules.push_back(std::move(mod));
    }

    IWorldModule* find(ShowcaseSceneId id) const {
        for (const auto& m : m_modules) {
            if (m->id() == id) return m.get();
        }
        return nullptr;
    }

    IWorldModule* findByAlias(std::string_view alias) const {
        for (const auto& m : m_modules) {
            for (const auto& a : m->cliAliases()) {
                if (a == alias) return m.get();
            }
        }
        return nullptr;
    }

    IWorldLiveHost* findLiveHost(ShowcaseSceneId id) const {
        if (IWorldModule* m = find(id)) return m->liveHost();
        return nullptr;
    }

    IWorldLiveHost* anyLiveHost() const {
        for (const auto& m : m_modules) {
            if (IWorldLiveHost* h = m->liveHost()) return h;
        }
        return nullptr;
    }

    const std::vector<std::unique_ptr<IWorldModule>>& modules() const { return m_modules; }

    void shutdownAll() {
        for (const auto& m : m_modules) m->shutdown();
    }

    const std::string& activeSaveSubdir() const { return m_activeSaveSubdir; }
    void setActiveSaveSubdir(std::string subdir) {
        m_activeSaveSubdir = subdir.empty() ? std::string("OpenWorld") : std::move(subdir);
    }

private:
    std::vector<std::unique_ptr<IWorldModule>> m_modules;
    std::string m_activeSaveSubdir = "OpenWorld";
};

// Ensures built-in world modules linked into the binary are registered once before CLI / Scene dispatch.
void ensureBuiltInWorldsRegistered();

} // namespace aether
