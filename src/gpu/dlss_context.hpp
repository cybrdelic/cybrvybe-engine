#pragma once

#include "core/types.hpp"
#include "gpu/vk_resources.hpp"
#include <glm/glm.hpp>
#include <chrono>
#include <string>
#include <vector>

struct NVSDK_NGX_Handle;
struct NVSDK_NGX_Parameter;

namespace aether {

class VkContext;

enum class UpscalerMode : u32 {
    NativeTSR = 0, // Built-in cross-vendor FSR-grade TSR + SVGF/A-Trous
    DLSS_SR   = 1, // NVIDIA DLSS 4.5 Transformer Super Resolution (uses SVGF/A-Trous -> DLSS-SR)
    DLSS_RR   = 2  // NVIDIA DLSS 4.5 Transformer Ray Reconstruction (replaces SVGF/A-Trous + TSR)
};

struct DlssSRInputs {
    const GpuImage* color = nullptr;         // pre-exposed linear HDR (renderW x renderH)
    const GpuImage* output = nullptr;        // upscaled linear HDR (outputW x outputH, storage)
    const GpuImage* depth = nullptr;         // HW [0,1] depth (renderW x renderH, R32F)
    const GpuImage* motionVectors = nullptr; // pixel-space curr->prev MVs (renderW x renderH, RG16F)
    u32 renderWidth = 0;
    u32 renderHeight = 0;
    f32 jitterOffsetX = 0.0f;                // pixel-space jitter offset [-0.5, 0.5]
    f32 jitterOffsetY = 0.0f;
    f32 frameTimeMs = 16.6f;
    bool reset = false;
};

struct DlssRRInputs {
    const GpuImage* color = nullptr;          // raw 1-SPP pre-exposed linear HDR (renderW x renderH)
    const GpuImage* output = nullptr;         // denoised + upscaled linear HDR (outputW x outputH, storage)
    const GpuImage* depth = nullptr;          // HW [0,1] depth (renderW x renderH, R32F)
    const GpuImage* motionVectors = nullptr;  // pixel-space curr->prev MVs (renderW x renderH, RG16F)
    const GpuImage* diffuseAlbedo = nullptr;  // linear diffuse albedo (renderW x renderH, RGBA16F)
    const GpuImage* specularAlbedo = nullptr; // EnvBRDFApprox2 specular albedo (renderW x renderH, RGBA16F)
    const GpuImage* normalsRough = nullptr;   // world normal.xyz + linear roughness in .w (RGBA16F)
    const GpuImage* specHitDist = nullptr;    // specular ray hit distance (R16F, 65504 for sky)
    const GpuImage* specMotionVectors = nullptr; // curvature-corrected virtual reflection MVs (RG16F)
    glm::mat4 worldToView{1.0f};
    glm::mat4 viewToClip{1.0f};
    u32 renderWidth = 0;
    u32 renderHeight = 0;
    f32 jitterOffsetX = 0.0f;
    f32 jitterOffsetY = 0.0f;
    f32 frameTimeMs = 16.6f;
    bool reset = false;
};

struct DlssFGInputs {
    const GpuImage* backbuffer = nullptr;     // tonemapped HUD-less scene frame (outputW x outputH)
    const GpuImage* outputInterp = nullptr;   // AI-interpolated output frame (outputW x outputH, storage)
    const GpuImage* depth = nullptr;          // HW [0,1] depth (renderW x renderH, R32F)
    const GpuImage* motionVectors = nullptr;  // pixel-space curr->prev MVs (renderW x renderH, RG16F)
    u32 renderWidth = 0;
    u32 renderHeight = 0;
    u32 outputWidth = 0;
    u32 outputHeight = 0;
    glm::mat4 viewToClip{1.0f};               // unjittered projection
    glm::mat4 clipToView{1.0f};
    glm::mat4 clipToPrevClip{1.0f};
    glm::mat4 prevClipToClip{1.0f};
    glm::vec3 camPos{0.0f};
    glm::vec3 camUp{0.0f, 1.0f, 0.0f};
    glm::vec3 camRight{1.0f, 0.0f, 0.0f};
    glm::vec3 camFwd{0.0f, 0.0f, -1.0f};
    f32 camNear = 0.05f;
    f32 camFar = 500.0f;
    f32 camFovRad = 0.8f;
    f32 camAspect = 16.0f / 9.0f;
    f32 jitterOffsetX = 0.0f;
    f32 jitterOffsetY = 0.0f;
    f32 pinholeOffsetX = 0.0f;
    f32 pinholeOffsetY = 0.0f;
    u64 frameId = 0;
    bool reset = false;
    bool isHdr = false;
};

class DlssContext {
public:
    static std::vector<std::string> queryRequiredInstanceExtensions();
    static std::vector<std::string> queryRequiredDeviceExtensions(VkInstance instance, VkPhysicalDevice physicalDevice);

    bool init(const VkContext& ctx);
    void shutdown(const VkContext& ctx);

    void dynamicFeatureSize(UpscalerMode mode, u32 outW, u32 outH, u32& w, u32& h);
    bool ensureFeature(const VkContext& ctx, UpscalerMode mode, u32 renderW, u32 renderH, u32 outputW, u32 outputH);
    void releaseFeature(const VkContext& ctx);

    bool ensureFrameGen(const VkContext& ctx, u32 renderW, u32 renderH, u32 outputW, u32 outputH, VkFormat backbufferFmt);
    void releaseFrameGen(const VkContext& ctx);

    bool evaluateSR(VkCommandBuffer cmd, const DlssSRInputs& in);
    bool evaluateRR(VkCommandBuffer cmd, const DlssRRInputs& in);
    bool evaluateFG(VkCommandBuffer cmd, const DlssFGInputs& in);

    bool isInitialized() const { return m_initialized; }
    bool isSRAvailable() const { return m_srAvailable; }
    bool isRRAvailable() const { return m_rrAvailable; }
    bool isFGAvailable() const { return m_fgAvailable; }
    bool isFeatureReady(UpscalerMode mode, u32 renderW, u32 renderH, u32 outputW, u32 outputH) const {
        return m_featureHandle != nullptr && m_activeMode == mode &&
               m_renderW == renderW && m_renderH == renderH &&
               m_outputW == outputW && m_outputH == outputH;
    }
    bool isFGReady() const { return m_fgHandle != nullptr; }
    bool isFGReady(u32 renderW, u32 renderH, u32 outputW, u32 outputH, VkFormat fmt) const {
        return m_fgHandle != nullptr &&
               m_fgRenderW == renderW && m_fgRenderH == renderH &&
               m_fgOutputW == outputW && m_fgOutputH == outputH &&
               m_fgFormat == fmt;
    }
    UpscalerMode activeMode() const { return m_activeMode; }

private:
    struct DynamicRange {
        UpscalerMode mode{};
        u32 outW{}, outH{}, optW{}, optH{}, minW{}, minH{}, maxW{}, maxH{};
    } m_range;
    bool m_initialized = false;
    bool m_srAvailable = false;
    bool m_rrAvailable = false;
    bool m_fgAvailable = false;

    NVSDK_NGX_Parameter* m_capParams = nullptr;
    NVSDK_NGX_Parameter* m_evalParams = nullptr;
    NVSDK_NGX_Parameter* m_fgEvalParams = nullptr;
    NVSDK_NGX_Handle*    m_featureHandle = nullptr;
    NVSDK_NGX_Handle*    m_fgHandle = nullptr;

    UpscalerMode m_activeMode = UpscalerMode::NativeTSR;
    UpscalerMode m_failedMode = UpscalerMode::NativeTSR;
    std::chrono::steady_clock::time_point m_retryAfter{};
    u32 m_renderW = 0;
    u32 m_renderH = 0;
    u32 m_outputW = 0;
    u32 m_outputH = 0;
    u32 m_fgRenderW = 0;
    u32 m_fgRenderH = 0;
    u32 m_fgOutputW = 0;
    u32 m_fgOutputH = 0;
    VkFormat m_fgFormat = VK_FORMAT_UNDEFINED;
    std::wstring m_appDataDir;
    std::wstring m_exeDir;
};

} // namespace aether
