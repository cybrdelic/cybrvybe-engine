#pragma once

#include "gpu/vk_context.hpp"
#include "gpu/vk_swapchain.hpp"
#include "gpu/vk_resources.hpp"
#include "gpu/shader_compiler.hpp"
#include "gpu/vk_accel.hpp"
#include "gpu/render_graph.hpp"
#include "gpu/dlss_context.hpp"
#include "scene/scene.hpp"
#include "physics/physics.hpp"
#include "gameplay/camera.hpp"

#include <array>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace aether {

enum class QualityPreset : u32 {
    Ultra  = 0, // 0.75x Ultra Quality, 3 bounces, 6 Atrous passes
    High   = 1, // 0.67x FSR Quality,   3 bounces, 6 Atrous passes
    Medium = 2, // 0.58x FSR Balanced,  2 bounces, 4 Atrous passes
    Low    = 3  // 0.50x FSR Perf,      2 bounces, 4 Atrous passes
};

struct RendererSettings {
    u32 spp = 1;
    u32 maxBounces = 6;
    u32 atrousPasses = 6;
    QualityPreset qualityPreset = QualityPreset::Ultra;
    UpscalerMode upscalerMode = UpscalerMode::NativeTSR;
    bool denoiserEnabled = true;
    bool dofEnabled = false;
    bool volumetricEnabled = true;
    bool bloomEnabled = true;
    bool vignetteEnabled = false;
    bool dispersionEnabled = true;
    bool progressiveAccum = true;
    bool offlineReference = false;

    // Realtime path-tracing techniques & Dynamic Resolution Scaling (DRS)
    bool restirDIEnabled = true;
    bool restirGIEnabled = true;
    bool radianceCacheEnabled = true;
    f32 renderScale = 1.0f;
    bool dynamicResEnabled = false;
    bool flashlightEnabled = false;
    f32 flashlightBeamDeg = 13.0f;       // hotspot inner half-angle (6..34 deg)
    f32 flashlightSpillDeg = 28.0f;      // outer spill half-angle (14..54 deg)
    f32 flashlightIntensity = 85000.0f;  // luminous intensity (cd-scale)
    glm::vec3 flashlightColor{0.96f, 0.97f, 1.0f};
    bool useFlashlightOriginOverride = false;
    glm::vec3 flashlightOriginOverride{0.0f};
    f32 targetFps = 60.0f;
    f32 minRenderScale = 0.50f;
    f32 maxRenderScale = 0.85f;

    // AAA Game Post-FX & HDR Display
    bool chromaticAberrationEnabled = false;
    bool filmGrainEnabled = false;
    bool lensFlareEnabled = false;
    bool motionBlurEnabled = false;
    bool colorGradingEnabled = false;
    bool hdrOutputEnabled = true;
    bool dlssFrameGenEnabled = false;
    bool reflexEnabled = true;
    bool reflexBoost = true;
    u32 maxFps = 0; // 0 = uncapped (Reflex minimumIntervalUs = 0)

    f32 bloomStrength = 0.014f;
    f32 chromaticAberration = 0.0022f;
    f32 filmGrainStrength = 0.012f;
    f32 vignetteStrength = 0.28f;
    f32 lensFlareStrength = 0.20f;
    f32 motionBlurStrength = 0.45f;
    f32 sharpenStrength = 0.28f;
    f32 hdrPeakNits = 800.0f;
    f32 hdrPaperWhiteNits = 203.0f;
    f32 colorTemperature = 0.04f;
    f32 colorTint = 0.0f;
    f32 colorContrast = 1.04f;
    f32 colorSaturation = 1.06f;

    // Next-Gen Visual Showcase FX (Wet Rain Puddles, Animated Water Caustics, GPU Fire/Ember Particles)
    f32 rainWetness = 0.0f;
    f32 puddleCoverage = 0.55f;
    f32 rainIntensity = 0.0f;
    f32 waterCausticsStrength = 0.82f;
    bool fireParticlesEnabled = true;

    f32 fireflyClamp = 60.0f; // multiplier over Lmax (in physical white units)
    ToneMapperMode toneMapper = ToneMapperMode::AgX;
    DebugViewMode debugView = DebugViewMode::Beauty;

    void applyGameEffectsPreset() {
        bloomEnabled = true;
        bloomStrength = 0.008f;
        lensFlareEnabled = true;
        lensFlareStrength = 0.025f;
        motionBlurEnabled = false;
        motionBlurStrength = 0.08f;
        chromaticAberrationEnabled = true;
        chromaticAberration = 0.0005f;
        colorGradingEnabled = true;
        colorTemperature = 0.00f;
        colorTint = 0.0f;
        colorContrast = 1.00f;
        colorSaturation = 1.00f;
        vignetteEnabled = true;
        vignetteStrength = 0.02f;
        filmGrainEnabled = false;
        filmGrainStrength = 0.0020f;
        sharpenStrength = 0.22f;
        hdrOutputEnabled = true;
    }

    void applyCleanPostFxPreset() {
        lensFlareEnabled = false;
        motionBlurEnabled = false;
        chromaticAberrationEnabled = false;
        colorGradingEnabled = false;
        vignetteEnabled = false;
        filmGrainEnabled = false;
        bloomStrength = 0.014f;
        sharpenStrength = 0.22f;
    }

    void applySceneEnvironmentFX(const SceneEnvironment& env) {
        if (env.interactiveRenderScale > 0.0f && !offlineReference) {
            renderScale = std::clamp(env.interactiveRenderScale, 0.50f, 1.00f);
            maxBounces = std::max(maxBounces, 3u);
        }
        if (env.neutralAuthoredRadiance) {
            applyCleanPostFxPreset();
            volumetricEnabled = false;
            rainWetness = 0.0f;
            puddleCoverage = 0.0f;
            rainIntensity = 0.0f;
            dofEnabled = env.defaultDofEnabled;
            bloomStrength = env.defaultBloomStrength;
            if (env.defaultColorGrading) {
                colorGradingEnabled = true;
                colorTemperature = env.defaultColorTemp;
                colorTint = env.defaultColorTint;
                colorContrast = env.defaultColorContrast;
                colorSaturation = env.defaultColorSaturation;
            }
            return;
        }
        volumetricEnabled = (env.fogDensity > 0.004f);
        rainWetness = env.defaultRainWetness;
        puddleCoverage = env.defaultPuddleCoverage;
        rainIntensity = env.defaultRainIntensity;
        waterCausticsStrength = env.defaultWaterCaustics;
        dofEnabled = env.defaultDofEnabled;
        lensFlareEnabled = env.defaultAnamorphicFlare;
        lensFlareStrength = env.defaultFlareStrength;
        vignetteEnabled = env.defaultVignette;
        vignetteStrength = env.defaultVignetteStrength;
        filmGrainEnabled = env.defaultFilmGrain;
        filmGrainStrength = env.defaultGrainStrength;
        colorGradingEnabled = env.defaultColorGrading;
        colorTemperature = env.defaultColorTemp;
        colorTint = env.defaultColorTint;
        colorContrast = env.defaultColorContrast;
        colorSaturation = env.defaultColorSaturation;
        bloomStrength = env.defaultBloomStrength;
    }

    void applyQualityPreset(QualityPreset p) {
        qualityPreset = p;
        offlineReference = false;
        restirDIEnabled = true;
        restirGIEnabled = true;
        radianceCacheEnabled = true;
        denoiserEnabled = true;
        dofEnabled = false;
        spp = 1;
        switch (p) {
            case QualityPreset::Ultra:
                renderScale = 0.75f; maxBounces = 3; atrousPasses = 6; sharpenStrength = 0.26f; break;
            case QualityPreset::High:
                renderScale = 0.67f; maxBounces = 3; atrousPasses = 6; sharpenStrength = 0.30f; break;
            case QualityPreset::Medium:
                renderScale = 0.58f; maxBounces = 2; atrousPasses = 4; sharpenStrength = 0.34f; break;
            case QualityPreset::Low:
                renderScale = 0.50f; maxBounces = 2; atrousPasses = 4; sharpenStrength = 0.38f; break;
        }
    }

    void applyRealtimePreset() {
        applyQualityPreset(QualityPreset::Ultra);
        renderScale = 1.0f;
    }

    void applyInteractiveRealtimePreset(bool dlssRRAvailable, bool dlssSRAvailable, bool dlssFGAvailable = false) {
        applyQualityPreset(QualityPreset::Medium);
        offlineReference = false;
        progressiveAccum = false; // never flip DLSS off/on when stopping or starting camera motion
        dynamicResEnabled = false;
        volumetricEnabled = true;
        bloomEnabled = true;
        applyCleanPostFxPreset();
        if (dlssRRAvailable) {
            upscalerMode = UpscalerMode::DLSS_RR;
            renderScale = 0.50f; // DLSS 4.5 Transformer Performance (Preset E): 70-100+ FPS @ 1080p with native-grade sharpness
        } else if (dlssSRAvailable) {
            upscalerMode = UpscalerMode::DLSS_SR;
            renderScale = 0.58f;
        } else {
            upscalerMode = UpscalerMode::NativeTSR;
            renderScale = 0.58f;
        }
        // Default Frame Gen OFF in interactive Studio: DLSS 4.5 RR + Ada SER already runs ~90+ real FPS,
        // whereas single-queue dual-present FG halves real loop rate on 60Hz DWM panels and triggers an nvoglv64 vkDestroyPipeline hang.
        (void)dlssFGAvailable;
        dlssFrameGenEnabled = false;
    }

    void applyUnbiasedReferencePreset() {
        restirDIEnabled = false;
        restirGIEnabled = false;
        radianceCacheEnabled = false;
        denoiserEnabled = false;
        progressiveAccum = true;
        dynamicResEnabled = false;
        upscalerMode = UpscalerMode::NativeTSR;
        dlssFrameGenEnabled = false;
        renderScale = 1.0f;
        spp = 1;
        maxBounces = 8;
        applyCleanPostFxPreset();
    }
};

struct VerifyGateMetrics {
    f64 avgMs = 0.0;
    f64 fps = 0.0;
    f64 meanLuma = 0.0;
    f64 meanDiff = 0.0;
    f64 pctGt20 = 0.0;
    f64 leftCurtLuma = 0.0;
    f64 rightCurtLuma = 0.0;
    f64 leftColLuma = 0.0;
    u64 nanCount = 0;
    u32 framesMeasured = 0;
};

class Renderer {
public:
    bool init(GLFWwindow* window, u32 width, u32 height, bool headless, bool enableDlss = true);
    void shutdown();

    void resize(u32 width, u32 height);
    void syncSceneResources(Scene& scene);
    bool reloadShaders(const std::function<void(u32 done, u32 total, const char* phase)>& onProgress = {});

    void resetAccumulation();
    void requestDlssReset() { m_dlssNeedsReset = true; }
    void resetCacheAndExposure(f32 initialEV100);
    u32 accumFrameCount() const { return m_accumFrameCount; }

    void beginInteractiveFrame(const RendererSettings& settings);
    void renderInteractiveFrame(Scene& scene, PhysicalCamera& camera, const RendererSettings& settings,
                                f32 totalTime, f32 dt, bool sceneSimulating,
                                const std::function<void(VkCommandBuffer)>& drawImGuiOverlay);

    void renderLoadingFrame(const std::function<void(VkCommandBuffer)>& drawImGuiOverlay);

    bool renderHeadlessToPNG(Scene& scene, PhysicalCamera& camera, const RendererSettings& settings,
                             u32 totalSamples, const std::string& outPngPath);

    bool runRealtimeBenchmark(Scene& scene, PhysicalCamera& camera, const RendererSettings& settings, u32 frames);
    bool runVerifyGate(Scene& scene, PhysicalCamera& camera, const RendererSettings& settings, u32 frames,
                       VerifyGateMetrics& outMetrics);
    bool recordRealtimeRaw(Scene& scene, PhysicalCamera& camera, const RendererSettings& settings,
                           u32 frames, const std::string& outRawPath,
                           const std::string& camMotionMode = "default",
                           const std::string& courseConfigPath = "");

    bool captureOutputPNG(const std::string& outPngPath);

    ExposureStateGPU readExposureState() const;
    HdrDisplayMode hdrDisplayMode() const { return m_swapchain.hdrMode(); }
    const VkContext& context() const { return m_ctx; }
    const std::vector<PassTiming>& passTimings() const { return m_renderGraph.timings(); }
    u32 width() const { return m_width; }
    u32 height() const { return m_height; }
    u32 renderWidth() const { return m_renderWidth; }
    u32 renderHeight() const { return m_renderHeight; }
    f32 activeRenderScale() const { return m_activeRenderScale; }
    bool supportsReflex() const { return !m_headless && m_ctx.supportsLowLatency2() && m_reflexSleepSem != VK_NULL_HANDLE; }
    f32 reflexPcLatencyMs() const { return m_reflexPcLatencyMs; }
    bool isDlssSRAvailable() const { return m_dlss.isSRAvailable(); }
    bool isDlssRRAvailable() const { return m_dlss.isRRAvailable(); }
    bool isDlssFGAvailable() const { return m_dlss.isFGAvailable(); }
    bool isDlssActive() const { return m_dlssActiveThisFrame; }
    bool isDlssFGActive() const { return m_dlssFGActiveThisFrame && m_dlssFGHasValidInterp; }
    UpscalerMode activeUpscaler() const { return m_dlssActiveThisFrame ? m_dlss.activeMode() : UpscalerMode::NativeTSR; }

    static bool runShaderCompileSelfTest();

private:
    static constexpr u32 BLOOM_MIPS = 4;
    static constexpr u32 VOL_FROXEL_W = 320;
    static constexpr u32 VOL_FROXEL_H = 180;
    static constexpr u32 VOL_FROXEL_D = 128;
    static constexpr u32 FLUID_W = 144;
    static constexpr u32 FLUID_H = 136;
    static constexpr u32 FLUID_D = 144;
    static constexpr u32 ARENA_FLUID_W = 192;
    static constexpr u32 ARENA_FLUID_H = 128;
    static constexpr u32 ARENA_FLUID_D = 192;
    static constexpr u32 WATER_WAVE_RES = 1024;
    static constexpr u32 WATER_WAVE_LAYERS = 3;
    static constexpr u32 GPU_PARTICLE_COUNT = 512;
    static constexpr u32 MAX_PARTICLE_EMITTERS = 24;

    bool createDescriptorsAndPipelines();
    void destroyPipelines();
    void persistPipelineCache();
    bool ensurePathtraceRefPipeline();
    bool ensureNonRrPipelines(bool needRestirGI);
    void createResolutionImages(u32 outW, u32 outH, f32 renderScale);
    void destroyResolutionImages();
    void recreateSwapchainSemaphores();
    void stepFrameWeatherSim(Scene& scene, const PhysicalCamera& camera, const RendererSettings& settings, f32 totalTime, f32 dt);
    void updateSceneBuffers(Scene& scene, const PhysicalCamera& camera, const RendererSettings& settings, f32 totalTime, f32 dt);
    void updateSet0Bindings();
    void updateStaticDescriptorBindings();
    void updateDynamicResolution(const RendererSettings& settings, f64 lastGpuMs);
    void prepareDlssFeature(const RendererSettings& settings);
    void recordComputeGraph(VkCommandBuffer cmd, const PhysicalCamera& camera, const RendererSettings& settings, bool simOnly = false);

    VkContext m_ctx;
    VkSwapchain m_swapchain;
    VkAccelManager m_accel;
    RenderGraph m_renderGraph;
    ShaderCompiler m_shaderCompiler;
    DlssContext m_dlss;
    bool m_dlssActiveThisFrame = false;
    bool m_dlssFGActiveThisFrame = false;
    bool m_dlssFGHasValidInterp = false;
    bool m_dlssNeedsReset = true;
    u64 m_dlssFGFrameId = 0;
    CameraUBO m_lastCamUbo{};
    f32 m_lastFogDensity = 0.0f;
    bool m_hasLastLighting = false;
    glm::vec3 m_lastSunDir{0.0f, 1.0f, 0.0f};
    f32 m_lastSunIntensity = 0.0f;
    f32 m_lastSkyExposure = 0.0f;
    f32 m_lastEnvIntensity = 0.0f;
    f32 m_lastDynLightPower = 0.0f;
    glm::vec3 m_lastDynLightMoment{0.0f};
    u32 m_dynamicLightingHoldFrames = 0;
    u32 m_radCacheFastFrames = 0;
    bool m_radCacheNeedsClear = false;
    u32 m_radCacheAge = 0;
    bool m_hasLastCamPose = false;
    glm::vec3 m_lastCamPos{0.0f};
    glm::vec3 m_lastCamFwd{0.0f, 0.0f, -1.0f};

    bool m_headless = false;
    u32 m_width = 1280;
    u32 m_height = 720;
    u32 m_renderWidth = 1280;
    u32 m_renderHeight = 720;
    u32 m_prevRenderWidth = 1280;
    u32 m_prevRenderHeight = 720;
    u32 m_allocRenderWidth = 1280;
    u32 m_allocRenderHeight = 720;
    f32 m_activeRenderScale = 1.0f;
    f32 m_drsAvgGpuMs = 16.0f;
    f32 m_lastFrameDtMs = 16.6f;
    f32 m_lastSimTime = 0.0f;
    bool m_lightingCutThisFrame = false;
    bool m_fluidNeedsWarmup = true;
    bool m_hasBrazierFluidThisFrame = false;
    u32 m_activeBrazierCount = 0;
    u32 m_prevBrazierCount = 0;
    bool m_hasArenaFluidThisFrame = false;
    bool m_hasWaterWaveThisFrame = false;
    bool m_arenaFluidActive = false;
    bool m_arenaNeedsClear = true;
    u32 m_arenaResidualFrames = 0;
    glm::vec3 m_arenaBoxMin{-6.4f, -0.32f, -6.4f};
    glm::ivec3 m_arenaScrollDelta{0};
    bool m_waterWaveNeedsClear = true;
    bool m_hasWaterOrigin = false;
    glm::vec2 m_waterCoarseMin{-12.8f, -12.8f};
    glm::vec2 m_waterFineMin{-2.2f, -2.2f};
    glm::ivec2 m_waterCoarseScroll{0};
    glm::ivec2 m_waterFineScroll{0};
    PhysicsWorld m_rainQueryPhysics{};
    PhysicsWorld m_capturePhysics{};
    u32 m_drsCooldown = 0;
    u32 m_frameIndex = 0;
    u32 m_accumFrameCount = 1;
    u32 m_emissiveCount = 0;
    u32 m_stillFrames = 0;

    VkSampler m_linearSampler = VK_NULL_HANDLE;
    VkSampler m_clampSampler = VK_NULL_HANDLE;
    VkSampler m_envSampler = VK_NULL_HANDLE;
    GpuImage m_defaultEnvMap{};
    GpuImage m_envMap{};
    std::string m_loadedEnvMapPath{};
    bool m_loadedEnvPreservesRadiance = false;
    bool m_envHasSolarPeak = false;
    float m_envStorageScale = 1.0f;
    glm::vec3 m_envPeakDirLocal{0.0f, 1.0f, 0.0f};
    u32 m_envMipLevels = 1;

    // Scene GPU buffers
    GpuBuffer m_cameraUBO{};
    GpuBuffer m_settingsUBO{};
    GpuBuffer m_materialSSBO{};
    GpuBuffer m_instanceSSBO{};
    GpuBuffer m_emissiveSSBO{};
    GpuBuffer m_dynamicLightSSBO{};
    GpuBuffer m_particleSSBO{};
    GpuBuffer m_projParticleSSBO{};
    GpuBuffer m_particleEmitterSSBO{};
    GpuBuffer m_fxSimStateSSBO{};
    GpuBuffer m_pyroEmissiveCdfSSBO{};
    GpuBuffer m_diReservoirCurr{};
    GpuBuffer m_diReservoirPrev{};
    GpuBuffer m_giReservoirCurr{};
    GpuBuffer m_giReservoirPrev{};
    GpuBuffer m_radianceCacheSSBO{};
    GpuBuffer m_exposureSSBO{};
    u32 m_materialCap = 0;
    u32 m_instanceCap = 0;
    u32 m_emissiveCap = 0;

    std::vector<GpuImage> m_sceneTextures;
    u32 m_maxBindlessTextures = 4096;
    u32 m_syncedClearVersion = 0;
    u32 m_syncedTexCount = 0;
    u32 m_syncedTexVersion = 0;

    // Internal render-scale G-Buffer, ReSTIR DI/GI, NRD Split Diffuse+Specular, Denoiser & Bloom images
    GpuImage m_gPosDepth{};
    GpuImage m_gGeomNormal{};
    GpuImage m_directRadiance{};
    GpuImage m_directSpec{};
    GpuImage m_rawRadiance{};
    GpuImage m_specRaw{};
    GpuImage m_albedo{};
    GpuImage m_normalDepth{};
    GpuImage m_prevNormalDepth{};
    GpuImage m_motionId{};
    GpuImage m_historyRadiance{};
    GpuImage m_historyRadiancePrev{};
    GpuImage m_specHistory{};
    GpuImage m_specHistoryPrev{};
    GpuImage m_historyMoments{};
    GpuImage m_historyMomentsPrev{};
    GpuImage m_currNormalDepthOut{};
    GpuImage m_denoisePing{};
    GpuImage m_denoisePong{};
    GpuImage m_specPing{};
    GpuImage m_specPong{};
    GpuImage m_currMoments{};
    GpuImage m_albedoHistory{};
    GpuImage m_outputLDR{};  // full output resolution
    GpuImage m_taaCurr{};    // pre-CAS clean TAAU output image
    GpuImage m_taaHistory{}; // display-res previous frame for Halton-8 TAAU
    std::array<GpuImage, BLOOM_MIPS> m_bloomMips{};

    // 3D Temporal Froxel Volumetric Fog (160x90x64 exponential radial depth)
    GpuImage m_volFroxelCurr{};
    GpuImage m_volFroxelPrev{};
    GpuImage m_volFroxelAccum{};

    // Real-Time GPU 3D Navier-Stokes Fire & Smoke Fluid Grids:
    // Grid 0: High-Detail Hearth Brazier Solver (96x144x96)
    GpuImage m_fluidVelA{};
    GpuImage m_fluidVelB{};
    GpuImage m_fluidFieldA{};
    GpuImage m_fluidFieldB{};
    GpuImage m_fluidPressA{};
    GpuImage m_fluidPressB{};
    GpuImage m_fluidSolidMask{};
    // Grid 1: World-Anchored Action Arena Solver (192x128x192)
    GpuImage m_arenaVelA{};
    GpuImage m_arenaVelB{};
    GpuImage m_arenaFieldA{};
    GpuImage m_arenaFieldB{};
    GpuImage m_arenaPressA{};
    GpuImage m_arenaPressB{};
    GpuImage m_arenaSolidMask{};

    // Real-Time GPU 2D Shallow-Water Gravity-Capillary Wave PDE (1024x1024x2 cascades)
    GpuImage m_waterWaveA{};
    GpuImage m_waterWaveB{};

    // Pre-DLSS Path-Traced Heterogeneous Volumetric Fire/Smoke Buffers (internal render resolution)
    GpuImage m_pyroVolRadTrans{};
    GpuImage m_pyroVolMotionDepth{};

    // Pre-Tonemap Post-DLSS Linear HDR FX & Physical Bokeh DoF buffers (full output resolution)
    GpuImage m_fxHDR{};
    GpuImage m_dofHDR{};

    // NVIDIA DLSS 4.5 (SR + RR) prepared inputs & full-res HDR output
    GpuImage m_dlssColor{};
    GpuImage m_dlssMotion{};
    GpuImage m_dlssDepth{};
    GpuImage m_dlssDiffAlbedo{};
    GpuImage m_dlssSpecAlbedo{};
    GpuImage m_dlssNormalsRough{};
    GpuImage m_dlssSpecHitDist{};
    GpuImage m_dlssSpecMotion{};
    GpuImage m_dlssOutput{};
    GpuImage m_dlssgInterp{};

    // Descriptors
    VkDescriptorPool m_descPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_set0Layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_set1Layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_set2Layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_dlssPrepSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_fluidSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_waterWaveSetLayout = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_set0{};
    std::array<VkDescriptorSet, 2> m_set1{};
    std::array<VkDescriptorSet, BLOOM_MIPS> m_bloomDownSets{};
    std::array<VkDescriptorSet, BLOOM_MIPS> m_bloomUpSets{};
    VkDescriptorSet m_dlssPrepSet = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_fluidSet{};
    std::array<VkDescriptorSet, 2> m_arenaFluidSet{};
    std::array<VkDescriptorSet, 2> m_waterWaveSet{};

    // Compute Pipelines
    VkPipelineCache m_pipelineCache = VK_NULL_HANDLE;
    VkPipelineLayout m_mainPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_restirPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_atrousPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_bloomPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_dlssPrepPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_fluidPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_waterWavePipeLayout = VK_NULL_HANDLE;

    struct RtRayGenPass {
        VkPipeline pipe = VK_NULL_HANDLE;
        GpuBuffer sbt{};
        VkStridedDeviceAddressRegionKHR rgen{};
    };

    VkPipeline m_gbufferPipe = VK_NULL_HANDLE;
    VkPipeline m_restirDIPipe = VK_NULL_HANDLE;
    VkPipeline m_pathtraceSpecPipe = VK_NULL_HANDLE;
    VkPipeline m_pathtracePipe = VK_NULL_HANDLE;
    VkPipeline m_pathtraceRefPipe = VK_NULL_HANDLE;
    RtRayGenPass m_gbufferRt{};
    RtRayGenPass m_pathtraceSpecRt{};
    RtRayGenPass m_pathtraceGiRt{};
    bool m_useRtGbuf = true;
    bool m_useRtSpec = true;
    bool m_useRtGi   = true;
    VkPipeline m_volumetricsPipe = VK_NULL_HANDLE;
    VkPipeline m_volInjectPipe = VK_NULL_HANDLE;
    VkPipeline m_volIntegratePipe = VK_NULL_HANDLE;
    VkPipeline m_restirGIPipe = VK_NULL_HANDLE;
    VkPipeline m_cacheResolvePipe = VK_NULL_HANDLE;
    VkPipeline m_temporalPipe = VK_NULL_HANDLE;
    VkPipeline m_atrousPipe = VK_NULL_HANDLE;
    VkPipeline m_autoExposurePipe = VK_NULL_HANDLE;
    VkPipeline m_bloomDownPipe = VK_NULL_HANDLE;
    VkPipeline m_bloomUpPipe = VK_NULL_HANDLE;
    VkPipeline m_tonemapPipe = VK_NULL_HANDLE;
    VkPipeline m_dlssPrepPipe = VK_NULL_HANDLE;
    VkPipeline m_particlesSimPipe = VK_NULL_HANDLE;
    VkPipeline m_fireFluidPipe = VK_NULL_HANDLE;
    VkPipeline m_pyroCdfPipe = VK_NULL_HANDLE;
    VkPipeline m_waterWavePipe = VK_NULL_HANDLE;
    VkPipeline m_volPyroRtPipe = VK_NULL_HANDLE;
    VkPipeline m_sceneFxPrepPipe = VK_NULL_HANDLE;
    VkPipeline m_dofBokehPipe = VK_NULL_HANDLE;
    u32 m_activeParticleEmitterCount = 0;
    std::unordered_map<std::string, u64> m_loadedShaderHashes;

    VkCommandBuffer m_cmd = VK_NULL_HANDLE;
    VkSemaphore m_imgAvailSem = VK_NULL_HANDLE;
    std::vector<VkSemaphore> m_renderDoneSems;
    VkFence m_inFlightFence = VK_NULL_HANDLE;

    // NVIDIA Reflex Low Latency (VK_NV_low_latency2)
    VkSemaphore m_reflexSleepSem = VK_NULL_HANDLE;
    u64 m_reflexSleepVal = 0;
    u64 m_reflexPresentId = 1;
    bool m_reflexModeDirty = true;
    bool m_lastReflexEnabled = false;
    bool m_lastReflexBoost = false;
    u32 m_lastMaxFps = 0;
    f32 m_reflexPcLatencyMs = 0.0f;

    VkDescriptorPool m_imguiPool = VK_NULL_HANDLE;
    bool m_imguiInitialized = false;
    GLFWwindow* m_window = nullptr;
};

} // namespace aether
