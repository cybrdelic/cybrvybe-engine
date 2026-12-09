#pragma once

#include "core/types.hpp"
#include "gpu/vk_resources.hpp"
#include <glm/glm.hpp>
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
    glm::mat4 worldToView{1.0f};
    glm::mat4 viewToClip{1.0f};
    u32 renderWidth = 0;
    u32 renderHeight = 0;
    f32 jitterOffsetX = 0.0f;
    f32 jitterOffsetY = 0.0f;
    f32 frameTimeMs = 16.6f;
    bool reset = false;
};

class DlssContext {
public:
    static std::vector<std::string> queryRequiredInstanceExtensions();
    static std::vector<std::string> queryRequiredDeviceExtensions(VkInstance instance, VkPhysicalDevice physicalDevice);

    bool init(const VkContext& ctx);
    void shutdown(const VkContext& ctx);

    bool ensureFeature(const VkContext& ctx, UpscalerMode mode, u32 renderW, u32 renderH, u32 outputW, u32 outputH);
    void releaseFeature(const VkContext& ctx);

    bool evaluateSR(VkCommandBuffer cmd, const DlssSRInputs& in);
    bool evaluateRR(VkCommandBuffer cmd, const DlssRRInputs& in);

    bool isInitialized() const { return m_initialized; }
    bool isSRAvailable() const { return m_srAvailable; }
    bool isRRAvailable() const { return m_rrAvailable; }
    bool isFeatureReady(UpscalerMode mode) const {
        return m_featureHandle != nullptr && m_activeMode == mode;
    }
    UpscalerMode activeMode() const { return m_activeMode; }

private:
    bool m_initialized = false;
    bool m_srAvailable = false;
    bool m_rrAvailable = false;

    NVSDK_NGX_Parameter* m_capParams = nullptr;
    NVSDK_NGX_Parameter* m_evalParams = nullptr;
    NVSDK_NGX_Handle*    m_featureHandle = nullptr;

    UpscalerMode m_activeMode = UpscalerMode::NativeTSR;
    u32 m_renderW = 0;
    u32 m_renderH = 0;
    u32 m_outputW = 0;
    u32 m_outputH = 0;
    std::wstring m_appDataDir;
    std::wstring m_exeDir;
};

} // namespace aether
