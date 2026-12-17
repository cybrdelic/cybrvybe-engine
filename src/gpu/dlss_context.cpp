#include "gpu/dlss_context.hpp"
#include "gpu/vk_context.hpp"
#include "core/log.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>

#if defined(AETHER_HAS_DLSS) && AETHER_HAS_DLSS
#include <nvsdk_ngx_vk.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_helpers_dlssd_vk.h>
#include <nvsdk_ngx_helpers_dlssg_vk.h>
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

std::string computeNgxDllFingerprint(const std::wstring& exeDir) {
    std::error_code ec;
    std::filesystem::path base(exeDir);
    const wchar_t* dlls[3] = { L"nvngx_dlss.dll", L"nvngx_dlssd.dll", L"nvngx_dlssg.dll" };
    std::ostringstream ss;
    for (const wchar_t* d : dlls) {
        std::filesystem::path p = base / d;
        if (std::filesystem::exists(p, ec)) {
            auto sz = std::filesystem::file_size(p, ec);
            auto mt = std::filesystem::last_write_time(p, ec).time_since_epoch().count();
            ss << sz << "_" << mt << ";";
        } else {
            ss << "0_0;";
        }
    }
    return ss.str();
}

bool readNgxExtCache(const std::filesystem::path& cachePath, const std::string& expectedKey, std::vector<std::string>& outExts) {
    std::ifstream ifs(cachePath);
    if (!ifs) return false;
    std::string key;
    if (!std::getline(ifs, key)) return false;
    if (!key.empty() && key.back() == '\r') key.pop_back();
    if (key != expectedKey) return false;
    outExts.clear();
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) outExts.push_back(line);
    }
    return true;
}

void writeNgxExtCache(const std::filesystem::path& cachePath, const std::string& key, const std::vector<std::string>& exts) {
    std::error_code ec;
    std::filesystem::path tmp = cachePath;
    tmp += ".tmp";
    std::ofstream ofs(tmp, std::ios::trunc);
    if (!ofs) return;
    ofs << key << "\n";
    for (const auto& e : exts) ofs << e << "\n";
    ofs.close();
    if (ofs) std::filesystem::rename(tmp, cachePath, ec);
}

} // namespace

std::vector<std::string> DlssContext::queryRequiredInstanceExtensions() {
    std::wstring exeDir = getExecutableDirectoryW();
    std::wstring dataDir = getNgxDataDirectoryW();
    const std::filesystem::path cachePath = std::filesystem::path(dataDir) / "ngx_inst_ext_cache_v1.txt";
    const std::string cacheKey = "v1|" + computeNgxDllFingerprint(exeDir);
    std::vector<std::string> cached;
    if (readNgxExtCache(cachePath, cacheKey, cached)) {
        return cached;
    }

    std::set<std::string> uniqueExts;
    const wchar_t* pathArr[1] = { exeDir.c_str() };

    NVSDK_NGX_Feature features[3] = {
        NVSDK_NGX_Feature_SuperSampling,
        NVSDK_NGX_Feature_RayReconstruction,
        NVSDK_NGX_Feature_FrameGeneration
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
    std::vector<std::string> out(uniqueExts.begin(), uniqueExts.end());
    writeNgxExtCache(cachePath, cacheKey, out);
    return out;
}

std::vector<std::string> DlssContext::queryRequiredDeviceExtensions(VkInstance instance, VkPhysicalDevice physicalDevice) {
    std::wstring exeDir = getExecutableDirectoryW();
    std::wstring dataDir = getNgxDataDirectoryW();
    VkPhysicalDeviceProperties pdProps{};
    vkGetPhysicalDeviceProperties(physicalDevice, &pdProps);
    std::ostringstream keySs;
    keySs << "v1|" << pdProps.vendorID << ":" << pdProps.deviceID << ":" << pdProps.driverVersion
          << "|" << computeNgxDllFingerprint(exeDir);
    const std::string cacheKey = keySs.str();
    const std::filesystem::path cachePath = std::filesystem::path(dataDir) / "ngx_dev_ext_cache_v1.txt";
    std::vector<std::string> cached;
    if (readNgxExtCache(cachePath, cacheKey, cached)) {
        return cached;
    }

    std::set<std::string> uniqueExts;
    const wchar_t* pathArr[1] = { exeDir.c_str() };

    NVSDK_NGX_Feature features[3] = {
        NVSDK_NGX_Feature_SuperSampling,
        NVSDK_NGX_Feature_RayReconstruction,
        NVSDK_NGX_Feature_FrameGeneration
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
    std::vector<std::string> out(uniqueExts.begin(), uniqueExts.end());
    writeNgxExtCache(cachePath, cacheKey, out);
    return out;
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
    int fgAvail = 0;
    NVSDK_NGX_Parameter_GetI(m_capParams, NVSDK_NGX_Parameter_SuperSampling_Available, &srAvail);
    NVSDK_NGX_Parameter_GetI(m_capParams, NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &rrAvail);
    NVSDK_NGX_Parameter_GetI(m_capParams, NVSDK_NGX_Parameter_FrameGeneration_Available, &fgAvail);
    m_srAvailable = (srAvail != 0);
    m_rrAvailable = (rrAvail != 0);
    m_fgAvailable = (fgAvail != 0);

    res = NVSDK_NGX_VULKAN_AllocateParameters(&m_evalParams);
    if (NVSDK_NGX_FAILED(res) || !m_evalParams) {
        AETHER_WARN("DLSS", "Failed to allocate NGX evaluation parameters (0x%08X).", static_cast<u32>(res));
        NVSDK_NGX_VULKAN_DestroyParameters(m_capParams);
        m_capParams = nullptr;
        NVSDK_NGX_VULKAN_Shutdown1(ctx.device());
        return false;
    }
    NVSDK_NGX_VULKAN_AllocateParameters(&m_fgEvalParams);

    m_initialized = true;
    AETHER_INFO("DLSS", "NVIDIA NGX Vulkan initialized: DLSS 4.5 SR=%s, DLSS 4.5 RR=%s, DLSS 4 FG=%s",
        m_srAvailable ? "AVAILABLE" : "unavailable",
        m_rrAvailable ? "AVAILABLE" : "unavailable",
        m_fgAvailable ? "AVAILABLE" : "unavailable");
    return true;
}

void DlssContext::releaseFeature(const VkContext& ctx) {
    if (m_featureHandle) {
        vkDeviceWaitIdle(ctx.device());
        NVSDK_NGX_VULKAN_ReleaseFeature(m_featureHandle);
        m_featureHandle = nullptr;
    }
    m_activeMode = UpscalerMode::NativeTSR;
    m_failedMode = UpscalerMode::NativeTSR;
    m_renderW = m_renderH = m_outputW = m_outputH = 0;
}

void DlssContext::releaseFrameGen(const VkContext& ctx) {
    if (m_fgHandle) {
        vkDeviceWaitIdle(ctx.device());
        NVSDK_NGX_VULKAN_ReleaseFeature(m_fgHandle);
        m_fgHandle = nullptr;
    }
    m_fgRenderW = m_fgRenderH = 0;
    m_fgOutputW = m_fgOutputH = 0;
    m_fgFormat = VK_FORMAT_UNDEFINED;
}

void DlssContext::shutdown(const VkContext& ctx) {
    m_range = {};
    if (!m_initialized) return;
    releaseFrameGen(ctx);
    releaseFeature(ctx);
    if (m_fgEvalParams) {
        NVSDK_NGX_VULKAN_DestroyParameters(m_fgEvalParams);
        m_fgEvalParams = nullptr;
    }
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
    m_fgAvailable = false;
}

// Cache the SDK range with the feature's output size. Evaluation still
// receives the actual input subrect. Missing bounds require exact sizes.
void DlssContext::dynamicFeatureSize(UpscalerMode mode, u32 outW, u32 outH, u32& w, u32& h) {
    if (!m_capParams || !m_initialized) return;
    auto& r = m_range;
    if (r.mode != mode || r.outW != outW || r.outH != outH) {
        r = {mode, outW, outH};
        void* callback = nullptr;
        auto* p = m_capParams;
        NVSDK_NGX_Parameter_GetVoidPointer(p, mode == UpscalerMode::DLSS_RR ?
            NVSDK_NGX_Parameter_DLSSDOptimalSettingsCallback : NVSDK_NGX_Parameter_DLSSOptimalSettingsCallback, &callback);
        if (!callback) return;
        constexpr auto quality = NVSDK_NGX_PerfQuality_Value_MaxQuality;
        NVSDK_NGX_Parameter_SetUI(p, NVSDK_NGX_Parameter_Width, outW);
        NVSDK_NGX_Parameter_SetUI(p, NVSDK_NGX_Parameter_Height, outH);
        NVSDK_NGX_Parameter_SetI(p, NVSDK_NGX_Parameter_PerfQualityValue, quality);
        NVSDK_NGX_Parameter_SetI(p, NVSDK_NGX_Parameter_RTXValue, 0);
        auto query = reinterpret_cast<PFN_NVSDK_NGX_DLSS_GetOptimalSettingsCallback>(callback);
        if (NVSDK_NGX_FAILED(query(p))) return;
        NVSDK_NGX_Parameter_GetUI(p, NVSDK_NGX_Parameter_OutWidth, &r.optW);
        NVSDK_NGX_Parameter_GetUI(p, NVSDK_NGX_Parameter_OutHeight, &r.optH);
        NVSDK_NGX_Parameter_GetUI(p, NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Min_Render_Width, &r.minW);
        NVSDK_NGX_Parameter_GetUI(p, NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Min_Render_Height, &r.minH);
        NVSDK_NGX_Parameter_GetUI(p, NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Max_Render_Width, &r.maxW);
        NVSDK_NGX_Parameter_GetUI(p, NVSDK_NGX_Parameter_DLSS_Get_Dynamic_Max_Render_Height, &r.maxH);
        AETHER_INFO("DLSS", "DRS range %ux%u to %ux%u, optimal %ux%u", r.minW,r.minH,r.maxW,r.maxH,r.optW,r.optH);
    }
    if (r.minW && r.minH && r.optH && choosePerfQuality(r.optW,outW) == NVSDK_NGX_PerfQuality_Value_MaxQuality &&
        w >= r.minW && h >= r.minH && w <= r.maxW && h <= r.maxH) {
        w = r.optW;
        h = r.optH;
    }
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
    // Failed creations have no active handle. Retry a different configuration immediately.
    if (m_failedMode == mode && m_renderW == renderW && m_renderH == renderH &&
        m_outputW == outputW && m_outputH == outputH &&
        std::chrono::steady_clock::now() < m_retryAfter) return false;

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
        AETHER_WARN("DLSS", "Failed to create %s feature (%ux%u -> %ux%u, %s): 0x%08X. Using native denoiser, retry in 5s",
            (mode == UpscalerMode::DLSS_RR) ? "DLSS-RR" : "DLSS-SR",
            renderW, renderH, outputW, outputH, perfQualityName(pq), static_cast<u32>(createRes));
        m_featureHandle = nullptr;
        m_failedMode = mode;
        m_renderW = renderW;
        m_renderH = renderH;
        m_outputW = outputW;
        m_outputH = outputH;
        m_retryAfter = std::chrono::steady_clock::now() + std::chrono::seconds(5);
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
    NVSDK_NGX_Resource_VK resSpecMV{};
    if (in.specMotionVectors) {
        resSpecMV = makeNgxImageRes(*in.specMotionVectors, false);
    }

    // GLM column-major col-vector memory layout matches NGX row-major row-vector layout;
    // unflip Vulkan's negative Y projection scale (m_proj[1][1] < 0) so NGX clip-space (+Y up) matches world/view (+Y up).
    glm::mat4 w2v = in.worldToView;
    glm::mat4 v2c = in.viewToClip;
    v2c[1][1] = std::abs(v2c[1][1]);
    v2c[2][1] = -v2c[2][1];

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
    if (in.specMotionVectors) {
        ep.pInMotionVectorsReflections = &resSpecMV;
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

bool DlssContext::ensureFrameGen(const VkContext& ctx, u32 renderW, u32 renderH, u32 outputW, u32 outputH, VkFormat backbufferFmt) {
    if (!m_initialized || !m_fgAvailable || !m_fgEvalParams) return false;
    if (m_fgHandle && m_fgRenderW == renderW && m_fgRenderH == renderH &&
        m_fgOutputW == outputW && m_fgOutputH == outputH && m_fgFormat == backbufferFmt) {
        return true;
    }

    releaseFrameGen(ctx);

    m_fgEvalParams->Reset();
    NVSDK_NGX_Parameter_SetUI(m_fgEvalParams, NVSDK_NGX_DLSSG_Parameter_Width, outputW);
    NVSDK_NGX_Parameter_SetUI(m_fgEvalParams, NVSDK_NGX_DLSSG_Parameter_Height, outputH);
    NVSDK_NGX_Parameter_SetUI(m_fgEvalParams, NVSDK_NGX_DLSSG_Parameter_InternalWidth, renderW);
    NVSDK_NGX_Parameter_SetUI(m_fgEvalParams, NVSDK_NGX_DLSSG_Parameter_InternalHeight, renderH);
    NVSDK_NGX_Parameter_SetUI(m_fgEvalParams, NVSDK_NGX_DLSSG_Parameter_DynamicResolution, 1u);
    NVSDK_NGX_Parameter_SetUI(m_fgEvalParams, NVSDK_NGX_DLSSG_Parameter_ResourceAlwaysProvided_Flags,
        NVSDK_NGX_DLSSG_ResourceFlags_Backbuffer |
        NVSDK_NGX_DLSSG_ResourceFlags_MVecs |
        NVSDK_NGX_DLSSG_ResourceFlags_Depth |
        NVSDK_NGX_DLSSG_ResourceFlags_OutputInterpolated);
    NVSDK_NGX_Parameter_SetUI(m_fgEvalParams, NVSDK_NGX_DLSSG_Parameter_ResourceNeverProvided_Flags,
        NVSDK_NGX_DLSSG_ResourceFlags_HUDLess |
        NVSDK_NGX_DLSSG_ResourceFlags_UI |
        NVSDK_NGX_DLSSG_ResourceFlags_UIAlpha |
        NVSDK_NGX_DLSSG_ResourceFlags_BidirectionalDistortionField |
        NVSDK_NGX_DLSSG_ResourceFlags_OutputReal |
        NVSDK_NGX_DLSSG_ResourceFlags_OutputDisableInterpolation);

    NVSDK_NGX_DLSSG_Create_Params cp{};
    cp.Width = outputW;
    cp.Height = outputH;
    cp.NativeBackbufferFormat = static_cast<unsigned int>(backbufferFmt);
    cp.RenderWidth = renderW;
    cp.RenderHeight = renderH;
    cp.DynamicResolutionScaling = true;

    NVSDK_NGX_Result createRes = NVSDK_NGX_Result_Fail;
    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        createRes = NGX_VK_CREATE_DLSSG(cmd, 1, 1, &m_fgHandle, m_fgEvalParams, &cp);
    });

    if (NVSDK_NGX_FAILED(createRes) || !m_fgHandle) {
        AETHER_WARN("DLSS", "Failed to create DLSS 4 Frame Generation feature (%ux%u, fmt=%d): 0x%08X",
            outputW, outputH, static_cast<int>(backbufferFmt), static_cast<u32>(createRes));
        m_fgHandle = nullptr;
        return false;
    }

    m_fgRenderW = renderW;
    m_fgRenderH = renderH;
    m_fgOutputW = outputW;
    m_fgOutputH = outputH;
    m_fgFormat = backbufferFmt;
    AETHER_INFO("DLSS", "Created DLSS 4 Frame Generation feature (%ux%u internal -> %ux%u output, 2x AI Optical Flow + Transformer)",
        renderW, renderH, outputW, outputH);
    return true;
}

bool DlssContext::evaluateFG(VkCommandBuffer cmd, const DlssFGInputs& in) {
    if (!m_fgHandle || !m_fgEvalParams) return false;
    if (!in.backbuffer || !in.outputInterp || !in.depth || !in.motionVectors) return false;
    if (in.renderWidth == 0 || in.renderHeight == 0 || in.outputWidth == 0 || in.outputHeight == 0) return false;
    if (in.renderWidth > m_fgRenderW || in.renderHeight > m_fgRenderH ||
        in.outputWidth > m_fgOutputW || in.outputHeight > m_fgOutputH) {
        AETHER_WARN("DLSS", "DLSS-G subrect exceeds created bounds (%ux%u/%ux%u > %ux%u/%ux%u), skipping frame",
            in.renderWidth, in.renderHeight, in.outputWidth, in.outputHeight,
            m_fgRenderW, m_fgRenderH, m_fgOutputW, m_fgOutputH);
        return false;
    }

    NVSDK_NGX_Resource_VK resBack   = makeNgxImageRes(*in.backbuffer, false);
    NVSDK_NGX_Resource_VK resDepth  = makeNgxImageRes(*in.depth, false);
    NVSDK_NGX_Resource_VK resMV     = makeNgxImageRes(*in.motionVectors, false);
    NVSDK_NGX_Resource_VK resInterp = makeNgxImageRes(*in.outputInterp, true);

    NVSDK_NGX_VK_DLSSG_Eval_Params ep{};
    ep.pBackbuffer = &resBack;
    ep.pDepth = &resDepth;
    ep.pMVecs = &resMV;
    ep.pOutputInterpFrame = &resInterp;

    NVSDK_NGX_DLSSG_Opt_Eval_Params opt{};
    opt.multiFrameCount = 1;
    opt.multiFrameIndex = 1;

    glm::mat4 ident(1.0f);
    std::memcpy(opt.cameraViewToClip, glm::value_ptr(in.viewToClip), sizeof(opt.cameraViewToClip));
    std::memcpy(opt.clipToCameraView, glm::value_ptr(in.clipToView), sizeof(opt.clipToCameraView));
    std::memcpy(opt.clipToLensClip,   glm::value_ptr(ident),         sizeof(opt.clipToLensClip));
    std::memcpy(opt.clipToPrevClip,   glm::value_ptr(in.clipToPrevClip), sizeof(opt.clipToPrevClip));
    std::memcpy(opt.prevClipToClip,   glm::value_ptr(in.prevClipToClip), sizeof(opt.prevClipToClip));

    const f32 invRW = 1.0f / static_cast<f32>(std::max(1u, in.renderWidth));
    const f32 invRH = 1.0f / static_cast<f32>(std::max(1u, in.renderHeight));
    opt.jitterOffset[0] = in.jitterOffsetX * 2.0f * invRW;
    opt.jitterOffset[1] = in.jitterOffsetY * 2.0f * invRH;
    opt.mvecScale[0] = invRW;
    opt.mvecScale[1] = invRH;
    opt.cameraPinholeOffset[0] = in.pinholeOffsetX;
    opt.cameraPinholeOffset[1] = in.pinholeOffsetY;
    opt.cameraPos[0] = in.camPos.x; opt.cameraPos[1] = in.camPos.y; opt.cameraPos[2] = in.camPos.z;
    opt.cameraUp[0]  = in.camUp.x;  opt.cameraUp[1]  = in.camUp.y;  opt.cameraUp[2]  = in.camUp.z;
    opt.cameraRight[0] = in.camRight.x; opt.cameraRight[1] = in.camRight.y; opt.cameraRight[2] = in.camRight.z;
    opt.cameraFwd[0] = in.camFwd.x; opt.cameraFwd[1] = in.camFwd.y; opt.cameraFwd[2] = in.camFwd.z;
    opt.cameraNear = in.camNear;
    opt.cameraFar = in.camFar;
    opt.cameraFOV = in.camFovRad;
    opt.cameraAspectRatio = in.camAspect;
    opt.colorBuffersHDR = in.isHdr;
    opt.depthInverted = false;
    opt.cameraMotionIncluded = true;
    opt.reset = in.reset;
    opt.automodeOverrideReset = false;
    opt.notRenderingGameFrames = false;
    opt.orthoProjection = false;
    opt.motionVectorsInvalidValue = 0.0f;
    opt.motionVectorsDilated = false;
    opt.menuDetectionEnabled = false;

    opt.mvecsSubrectBase = { 0, 0 };
    opt.mvecsSubrectSize = { in.renderWidth, in.renderHeight };
    opt.depthSubrectBase = { 0, 0 };
    opt.depthSubrectSize = { in.renderWidth, in.renderHeight };
    opt.backbufferSubrectBase = { 0, 0 };
    opt.backbufferSubrectSize = { in.outputWidth, in.outputHeight };
    opt.outputInterpSubrectBase = { 0, 0 };
    opt.outputInterpSubrectSize = { in.outputWidth, in.outputHeight };

    NVSDK_NGX_Parameter_SetULL(m_fgEvalParams, NVSDK_NGX_DLSSG_Parameter_BackbufferFrameID, in.frameId);
    NVSDK_NGX_Parameter_SetUI(m_fgEvalParams, NVSDK_NGX_DLSSG_Parameter_InternalWidth, in.renderWidth);
    NVSDK_NGX_Parameter_SetUI(m_fgEvalParams, NVSDK_NGX_DLSSG_Parameter_InternalHeight, in.renderHeight);

    NVSDK_NGX_Result r = NGX_VK_EVALUATE_DLSSG(cmd, m_fgHandle, m_fgEvalParams, &ep, &opt);
    if (NVSDK_NGX_FAILED(r)) {
        AETHER_WARN("DLSS", "DLSS-G evaluate failed (0x%08X)", static_cast<u32>(r));
        return false;
    }
    return true;
}

#else

std::vector<std::string> DlssContext::queryRequiredInstanceExtensions() { return {}; }
std::vector<std::string> DlssContext::queryRequiredDeviceExtensions(VkInstance, VkPhysicalDevice) { return {}; }
bool DlssContext::init(const VkContext&) { return false; }
void DlssContext::shutdown(const VkContext&) {}
void DlssContext::dynamicFeatureSize(UpscalerMode, u32, u32, u32&, u32&) {}
bool DlssContext::ensureFeature(const VkContext&, UpscalerMode, u32, u32, u32, u32) { return false; }
void DlssContext::releaseFeature(const VkContext&) {}
bool DlssContext::ensureFrameGen(const VkContext&, u32, u32, u32, u32, VkFormat) { return false; }
void DlssContext::releaseFrameGen(const VkContext&) {}
bool DlssContext::evaluateSR(VkCommandBuffer, const DlssSRInputs&) { return false; }
bool DlssContext::evaluateRR(VkCommandBuffer, const DlssRRInputs&) { return false; }
bool DlssContext::evaluateFG(VkCommandBuffer, const DlssFGInputs&) { return false; }

#endif

} // namespace aether
