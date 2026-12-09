#include "gpu/dlss_context.hpp"
#include "gpu/vk_context.hpp"
#include "core/log.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <set>

#if defined(AETHER_HAS_DLSS) && AETHER_HAS_DLSS
#include <nvsdk_ngx_vk.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_helpers_dlssd_vk.h>
#include <glm/gtc/type_ptr.hpp>
#ifdef _WIN32
#include <windows.h>
#endif
#endif

namespace aether {

#if defined(AETHER_HAS_DLSS) && AETHER_HAS_DLSS

namespace {

constexpr const char* AETHER_NGX_PROJECT_ID = "a85ae531-3b0d-45ab-8927-9425a309846a";
constexpr const char* AETHER_NGX_ENGINE_VER = "0.1.0";

std::wstring getExecutableDirectoryW() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH]{};
    DWORD len = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (len > 0 && len < MAX_PATH) {
        return std::filesystem::path(buf).parent_path().wstring();
    }
#endif
    return std::filesystem::current_path().wstring();
}

std::wstring getNgxDataDirectoryW() {
    std::error_code ec;
    std::filesystem::path dir = std::filesystem::temp_directory_path(ec) / "aether_ngx";
    if (ec) dir = std::filesystem::current_path() / "ngx_cache";
    std::filesystem::create_directories(dir, ec);
    return dir.wstring();
}

NVSDK_NGX_PerfQuality_Value choosePerfQuality(u32 renderW, u32 outputW) {
    f32 ratio = (outputW > 0) ? (static_cast<f32>(renderW) / static_cast<f32>(outputW)) : 1.0f;
    if (ratio >= 0.95f) return NVSDK_NGX_PerfQuality_Value_DLAA;
    if (ratio >= 0.64f) return NVSDK_NGX_PerfQuality_Value_MaxQuality;
    if (ratio >= 0.55f) return NVSDK_NGX_PerfQuality_Value_Balanced;
    if (ratio >= 0.45f) return NVSDK_NGX_PerfQuality_Value_MaxPerf;
    return NVSDK_NGX_PerfQuality_Value_UltraPerformance;
}

const char* perfQualityName(NVSDK_NGX_PerfQuality_Value pq) {
    switch (pq) {
        case NVSDK_NGX_PerfQuality_Value_DLAA:             return "DLAA";
        case NVSDK_NGX_PerfQuality_Value_UltraQuality:     return "UltraQuality";
        case NVSDK_NGX_PerfQuality_Value_MaxQuality:       return "Quality";
        case NVSDK_NGX_PerfQuality_Value_Balanced:         return "Balanced";
        case NVSDK_NGX_PerfQuality_Value_MaxPerf:          return "Performance";
        case NVSDK_NGX_PerfQuality_Value_UltraPerformance: return "UltraPerformance";
        default:                                           return "Unknown";
    }
}

NVSDK_NGX_Resource_VK makeNgxImageRes(const GpuImage& img, bool readWrite) {
    VkImageSubresourceRange range{};
    range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    range.baseMipLevel = 0;
    range.levelCount = 1;
    range.baseArrayLayer = 0;
    range.layerCount = 1;
    return NVSDK_NGX_Create_ImageView_Resource_VK(
        img.view, img.image, range, img.format, img.width, img.height, readWrite);
}

NVSDK_NGX_FeatureDiscoveryInfo makeDiscoveryInfo(
    NVSDK_NGX_Feature featureId,
    const std::wstring& dataDir,
    const wchar_t* const* pathPtr,
    NVSDK_NGX_FeatureCommonInfo& outCommon) {
    outCommon = {};
    outCommon.PathListInfo.Path = pathPtr;
    outCommon.PathListInfo.Length = 1;

    NVSDK_NGX_FeatureDiscoveryInfo info{};
    info.SDKVersion = NVSDK_NGX_Version_API;
    info.FeatureID = featureId;
    info.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Project_Id;
    info.Identifier.v.ProjectDesc.ProjectId = AETHER_NGX_PROJECT_ID;
    info.Identifier.v.ProjectDesc.EngineType = NVSDK_NGX_ENGINE_TYPE_CUSTOM;
    info.Identifier.v.ProjectDesc.EngineVersion = AETHER_NGX_ENGINE_VER;
    info.ApplicationDataPath = dataDir.c_str();
    info.FeatureInfo = &outCommon;
    return info;
}

} // namespace

std::vector<std::string> DlssContext::queryRequiredInstanceExtensions() {
    std::set<std::string> uniqueExts;
    std::wstring exeDir = getExecutableDirectoryW();
    std::wstring dataDir = getNgxDataDirectoryW();
    const wchar_t* pathArr[1] = { exeDir.c_str() };

    NVSDK_NGX_Feature features[2] = {
        NVSDK_NGX_Feature_SuperSampling,
        NVSDK_NGX_Feature_RayReconstruction
    };
    for (auto feat : features) {
        NVSDK_NGX_FeatureCommonInfo common{};
        NVSDK_NGX_FeatureDiscoveryInfo info = makeDiscoveryInfo(feat, dataDir, pathArr, common);
        uint32_t extCount = 0;
        VkExtensionProperties* extProps = nullptr;
        NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(&info, &extCount, &extProps);
        if (NVSDK_NGX_SUCCEED(r) && extProps) {
            for (uint32_t i = 0; i < extCount; ++i) {
                uniqueExts.insert(extProps[i].extensionName);
            }
        }
    }
    return std::vector<std::string>(uniqueExts.begin(), uniqueExts.end());
}

std::vector<std::string> DlssContext::queryRequiredDeviceExtensions(VkInstance instance, VkPhysicalDevice physicalDevice) {
    std::set<std::string> uniqueExts;
    std::wstring exeDir = getExecutableDirectoryW();
    std::wstring dataDir = getNgxDataDirectoryW();
    const wchar_t* pathArr[1] = { exeDir.c_str() };

    NVSDK_NGX_Feature features[2] = {
        NVSDK_NGX_Feature_SuperSampling,
        NVSDK_NGX_Feature_RayReconstruction
    };
    for (auto feat : features) {
        NVSDK_NGX_FeatureCommonInfo common{};
        NVSDK_NGX_FeatureDiscoveryInfo info = makeDiscoveryInfo(feat, dataDir, pathArr, common);
        uint32_t extCount = 0;
        VkExtensionProperties* extProps = nullptr;
        NVSDK_NGX_Result r = NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(instance, physicalDevice, &info, &extCount, &extProps);
        if (NVSDK_NGX_SUCCEED(r) && extProps) {
            for (uint32_t i = 0; i < extCount; ++i) {
                uniqueExts.insert(extProps[i].extensionName);
            }
        }
    }
    return std::vector<std::string>(uniqueExts.begin(), uniqueExts.end());
}

bool DlssContext::init(const VkContext& ctx) {
    if (m_initialized) return true;

    m_exeDir = getExecutableDirectoryW();
    m_appDataDir = getNgxDataDirectoryW();
    const wchar_t* pathArr[1] = { m_exeDir.c_str() };

    NVSDK_NGX_FeatureCommonInfo common{};
    common.PathListInfo.Path = pathArr;
    common.PathListInfo.Length = 1;
    common.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_OFF;

    NVSDK_NGX_Result res = NVSDK_NGX_VULKAN_Init_with_ProjectID(
        AETHER_NGX_PROJECT_ID,
        NVSDK_NGX_ENGINE_TYPE_CUSTOM,
        AETHER_NGX_ENGINE_VER,
        m_appDataDir.c_str(),
        ctx.instance(),
        ctx.physicalDevice(),
        ctx.device(),
        vkGetInstanceProcAddr,
        vkGetDeviceProcAddr,
        &common,
        NVSDK_NGX_Version_API);

    if (NVSDK_NGX_FAILED(res)) {
        AETHER_INFO("DLSS", "NVIDIA NGX unavailable on this GPU/driver (0x%08X) - using built-in TSR + SVGF.", static_cast<u32>(res));
        return false;
    }

    res = NVSDK_NGX_VULKAN_GetCapabilityParameters(&m_capParams);
    if (NVSDK_NGX_FAILED(res) || !m_capParams) {
        AETHER_WARN("DLSS", "Failed to query NGX capability parameters (0x%08X).", static_cast<u32>(res));
        NVSDK_NGX_VULKAN_Shutdown1(ctx.device());
        return false;
    }

    int srAvail = 0;
    int rrAvail = 0;
    NVSDK_NGX_Parameter_GetI(m_capParams, NVSDK_NGX_Parameter_SuperSampling_Available, &srAvail);
    NVSDK_NGX_Parameter_GetI(m_capParams, NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &rrAvail);
    m_srAvailable = (srAvail != 0);
    m_rrAvailable = (rrAvail != 0);

    res = NVSDK_NGX_VULKAN_AllocateParameters(&m_evalParams);
    if (NVSDK_NGX_FAILED(res) || !m_evalParams) {
        AETHER_WARN("DLSS", "Failed to allocate NGX evaluation parameters (0x%08X).", static_cast<u32>(res));
        NVSDK_NGX_VULKAN_DestroyParameters(m_capParams);
        m_capParams = nullptr;
        NVSDK_NGX_VULKAN_Shutdown1(ctx.device());
        return false;
    }

    m_initialized = true;
    AETHER_INFO("DLSS", "NVIDIA NGX Vulkan initialized: DLSS 4.5 SR=%s, DLSS 4.5 RR=%s",
        m_srAvailable ? "AVAILABLE" : "unavailable",
        m_rrAvailable ? "AVAILABLE" : "unavailable");
    return true;
}

void DlssContext::releaseFeature(const VkContext& ctx) {
    if (m_featureHandle) {
        vkDeviceWaitIdle(ctx.device());
        NVSDK_NGX_VULKAN_ReleaseFeature(m_featureHandle);
        m_featureHandle = nullptr;
    }
    m_activeMode = UpscalerMode::NativeTSR;
    m_renderW = m_renderH = m_outputW = m_outputH = 0;
}

void DlssContext::shutdown(const VkContext& ctx) {
    if (!m_initialized) return;
    releaseFeature(ctx);
    if (m_evalParams) {
        NVSDK_NGX_VULKAN_DestroyParameters(m_evalParams);
        m_evalParams = nullptr;
    }
    if (m_capParams) {
        NVSDK_NGX_VULKAN_DestroyParameters(m_capParams);
        m_capParams = nullptr;
    }
    NVSDK_NGX_VULKAN_Shutdown1(ctx.device());
    m_initialized = false;
    m_srAvailable = false;
    m_rrAvailable = false;
}

bool DlssContext::ensureFeature(const VkContext& ctx, UpscalerMode mode, u32 renderW, u32 renderH, u32 outputW, u32 outputH) {
    if (!m_initialized || mode == UpscalerMode::NativeTSR) return false;
    if (mode == UpscalerMode::DLSS_SR && !m_srAvailable) return false;
    if (mode == UpscalerMode::DLSS_RR && !m_rrAvailable) return false;

    if (m_featureHandle && m_activeMode == mode &&
        m_renderW == renderW && m_renderH == renderH &&
        m_outputW == outputW && m_outputH == outputH) {
        return true;
    }

    releaseFeature(ctx);

    m_evalParams->Reset();
    NVSDK_NGX_Parameter_SetI(m_evalParams, NVSDK_NGX_Parameter_FreeMemOnReleaseFeature, 1);

    NVSDK_NGX_PerfQuality_Value pq = choosePerfQuality(renderW, outputW);
    int createFlags = NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;

    NVSDK_NGX_Result createRes = NVSDK_NGX_Result_Fail;
    if (mode == UpscalerMode::DLSS_SR) {
        // Select DLSS 4.5 Transformer Render Presets (K for DLAA/Quality/Balanced, M for Performance, L for UltraPerf)
        NVSDK_NGX_Parameter_SetUI(m_evalParams, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_DLAA, NVSDK_NGX_DLSS_Hint_Render_Preset_K);
        NVSDK_NGX_Parameter_SetUI(m_evalParams, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Quality, NVSDK_NGX_DLSS_Hint_Render_Preset_K);
        NVSDK_NGX_Parameter_SetUI(m_evalParams, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Balanced, NVSDK_NGX_DLSS_Hint_Render_Preset_K);
        NVSDK_NGX_Parameter_SetUI(m_evalParams, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_Performance, NVSDK_NGX_DLSS_Hint_Render_Preset_M);
        NVSDK_NGX_Parameter_SetUI(m_evalParams, NVSDK_NGX_Parameter_DLSS_Hint_Render_Preset_UltraPerformance, NVSDK_NGX_DLSS_Hint_Render_Preset_L);

        NVSDK_NGX_DLSS_Create_Params cp{};
        cp.Feature.InWidth = renderW;
        cp.Feature.InHeight = renderH;
        cp.Feature.InTargetWidth = outputW;
        cp.Feature.InTargetHeight = outputH;
        cp.Feature.InPerfQualityValue = pq;
        cp.InFeatureCreateFlags = createFlags;
        cp.InEnableOutputSubrects = false;

        ctx.immediateSubmit([&](VkCommandBuffer cmd) {
            createRes = NGX_VULKAN_CREATE_DLSS_EXT1(ctx.device(), cmd, 1, 1, &m_featureHandle, m_evalParams, &cp);
        });
    } else if (mode == UpscalerMode::DLSS_RR) {
        // Select DLSS 4.5 Ray Reconstruction Transformer Preset E (rock-solid 1-SPP high-contrast GI stability; avoids Preset F RR2 white-speck passthrough)
        NVSDK_NGX_Parameter_SetUI(m_evalParams, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA, NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E);
        NVSDK_NGX_Parameter_SetUI(m_evalParams, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality, NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E);
        NVSDK_NGX_Parameter_SetUI(m_evalParams, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced, NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E);
        NVSDK_NGX_Parameter_SetUI(m_evalParams, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance, NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E);
        NVSDK_NGX_Parameter_SetUI(m_evalParams, NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance, NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E);

        NVSDK_NGX_DLSSD_Create_Params cp{};
        cp.InWidth = renderW;
        cp.InHeight = renderH;
        cp.InTargetWidth = outputW;
        cp.InTargetHeight = outputH;
        cp.InPerfQualityValue = pq;
        cp.InFeatureCreateFlags = createFlags;
        cp.InEnableOutputSubrects = false;
        cp.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
        cp.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Packed;
        cp.InUseHWDepth = NVSDK_NGX_DLSS_Depth_Type_HW;

        ctx.immediateSubmit([&](VkCommandBuffer cmd) {
            createRes = NGX_VULKAN_CREATE_DLSSD_EXT1(ctx.device(), cmd, 1, 1, &m_featureHandle, m_evalParams, &cp);
        });
    }

    if (NVSDK_NGX_FAILED(createRes) || !m_featureHandle) {
        AETHER_WARN("DLSS", "Failed to create %s feature (%ux%u -> %ux%u, %s): 0x%08X",
            (mode == UpscalerMode::DLSS_RR) ? "DLSS-RR" : "DLSS-SR",
            renderW, renderH, outputW, outputH, perfQualityName(pq), static_cast<u32>(createRes));
        m_featureHandle = nullptr;
        return false;
    }

    m_activeMode = mode;
    m_renderW = renderW;
    m_renderH = renderH;
    m_outputW = outputW;
    m_outputH = outputH;
    AETHER_INFO("DLSS", "Created %s feature (%ux%u -> %ux%u, %s, Transformer %s)",
        (mode == UpscalerMode::DLSS_RR) ? "DLSS 4.5 Ray Reconstruction" : "DLSS 4.5 Super Resolution",
        renderW, renderH, outputW, outputH, perfQualityName(pq),
        (mode == UpscalerMode::DLSS_RR) ? "Preset E" : ((pq == NVSDK_NGX_PerfQuality_Value_MaxPerf) ? "Preset M" : "Preset K"));
    return true;
}

bool DlssContext::evaluateSR(VkCommandBuffer cmd, const DlssSRInputs& in) {
    if (!m_featureHandle || m_activeMode != UpscalerMode::DLSS_SR) return false;
    if (!in.color || !in.output || !in.depth || !in.motionVectors) return false;

    NVSDK_NGX_Resource_VK resColor  = makeNgxImageRes(*in.color, false);
    NVSDK_NGX_Resource_VK resOut    = makeNgxImageRes(*in.output, true);
    NVSDK_NGX_Resource_VK resDepth  = makeNgxImageRes(*in.depth, false);
    NVSDK_NGX_Resource_VK resMV     = makeNgxImageRes(*in.motionVectors, false);

    NVSDK_NGX_VK_DLSS_Eval_Params ep{};
    ep.Feature.pInColor = &resColor;
    ep.Feature.pInOutput = &resOut;
    ep.pInDepth = &resDepth;
    ep.pInMotionVectors = &resMV;
    ep.InJitterOffsetX = in.jitterOffsetX;
    ep.InJitterOffsetY = in.jitterOffsetY;
    ep.InRenderSubrectDimensions = { in.renderWidth, in.renderHeight };
    ep.InReset = in.reset ? 1 : 0;
    ep.InMVScaleX = 1.0f;
    ep.InMVScaleY = 1.0f;
    ep.InPreExposure = 1.0f;
    ep.InExposureScale = 1.0f;
    ep.InFrameTimeDeltaInMsec = in.frameTimeMs;

    NVSDK_NGX_Result r = NGX_VULKAN_EVALUATE_DLSS_EXT(cmd, m_featureHandle, m_evalParams, &ep);
    if (NVSDK_NGX_FAILED(r)) {
        AETHER_WARN("DLSS", "DLSS-SR evaluate failed (0x%08X)", static_cast<u32>(r));
        return false;
    }
    return true;
}

bool DlssContext::evaluateRR(VkCommandBuffer cmd, const DlssRRInputs& in) {
    if (!m_featureHandle || m_activeMode != UpscalerMode::DLSS_RR) return false;
    if (!in.color || !in.output || !in.depth || !in.motionVectors ||
        !in.diffuseAlbedo || !in.specularAlbedo || !in.normalsRough) {
        return false;
    }

    NVSDK_NGX_Resource_VK resColor   = makeNgxImageRes(*in.color, false);
    NVSDK_NGX_Resource_VK resOut     = makeNgxImageRes(*in.output, true);
    NVSDK_NGX_Resource_VK resDepth   = makeNgxImageRes(*in.depth, false);
    NVSDK_NGX_Resource_VK resMV      = makeNgxImageRes(*in.motionVectors, false);
    NVSDK_NGX_Resource_VK resDiffAlb = makeNgxImageRes(*in.diffuseAlbedo, false);
    NVSDK_NGX_Resource_VK resSpecAlb = makeNgxImageRes(*in.specularAlbedo, false);
    NVSDK_NGX_Resource_VK resNormals = makeNgxImageRes(*in.normalsRough, false);
    NVSDK_NGX_Resource_VK resSpecHit{};
    if (in.specHitDist) {
        resSpecHit = makeNgxImageRes(*in.specHitDist, false);
    }

    // GLM is column-major (col-vector); pass row-vector/row-major matrices for NGX Vulkan RR
    glm::mat4 w2v = in.worldToView;
    glm::mat4 v2c = in.viewToClip;

    NVSDK_NGX_VK_DLSSD_Eval_Params ep{};
    ep.pInColor = &resColor;
    ep.pInOutput = &resOut;
    ep.pInDepth = &resDepth;
    ep.pInMotionVectors = &resMV;
    ep.pInDiffuseAlbedo = &resDiffAlb;
    ep.pInSpecularAlbedo = &resSpecAlb;
    ep.pInNormals = &resNormals;
    ep.pInRoughness = &resNormals; // Packed in normals.w (NVSDK_NGX_DLSS_Roughness_Mode_Packed)
    if (in.specHitDist) {
        ep.pInSpecularHitDistance = &resSpecHit;
    }
    ep.pInWorldToViewMatrix = glm::value_ptr(w2v);
    ep.pInViewToClipMatrix = glm::value_ptr(v2c);
    ep.InJitterOffsetX = in.jitterOffsetX;
    ep.InJitterOffsetY = in.jitterOffsetY;
    ep.InRenderSubrectDimensions = { in.renderWidth, in.renderHeight };
    ep.InReset = in.reset ? 1 : 0;
    ep.InMVScaleX = 1.0f;
    ep.InMVScaleY = 1.0f;
    ep.InPreExposure = 1.0f;
    ep.InExposureScale = 1.0f;
    ep.InFrameTimeDeltaInMsec = in.frameTimeMs;

    NVSDK_NGX_Result r = NGX_VULKAN_EVALUATE_DLSSD_EXT(cmd, m_featureHandle, m_evalParams, &ep);
    if (NVSDK_NGX_FAILED(r)) {
        AETHER_WARN("DLSS", "DLSS-RR evaluate failed (0x%08X)", static_cast<u32>(r));
        return false;
    }
    return true;
}

#else

std::vector<std::string> DlssContext::queryRequiredInstanceExtensions() { return {}; }
std::vector<std::string> DlssContext::queryRequiredDeviceExtensions(VkInstance, VkPhysicalDevice) { return {}; }
bool DlssContext::init(const VkContext&) { return false; }
void DlssContext::shutdown(const VkContext&) {}
bool DlssContext::ensureFeature(const VkContext&, UpscalerMode, u32, u32, u32, u32) { return false; }
void DlssContext::releaseFeature(const VkContext&) {}
bool DlssContext::evaluateSR(VkCommandBuffer, const DlssSRInputs&) { return false; }
bool DlssContext::evaluateRR(VkCommandBuffer, const DlssRRInputs&) { return false; }

#endif

} // namespace aether
