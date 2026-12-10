#include "gpu/shader_compiler.hpp"
#include "core/log.hpp"

#include <glslang/Public/ShaderLang.h>
#include <glslang/Public/ResourceLimits.h>
#include <SPIRV/GlslangToSpv.h>

#include <fstream>
#include <iomanip>
#include <sstream>
#include <unordered_set>

namespace aether {

static u64 fnv1a64(u64 h, const void* data, std::size_t len) {
    const auto* p = static_cast<const u8*>(data);
    for (std::size_t i = 0; i < len; ++i) {
        h ^= static_cast<u64>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

static void hashShaderRecursive(const std::filesystem::path& file, const std::filesystem::path& root,
                                std::unordered_set<std::string>& visited, u64& hash) {
    std::error_code ec;
    std::filesystem::path canon = std::filesystem::weakly_canonical(file, ec);
    std::string key = canon.string();
    if (!visited.insert(key).second) return;

    std::ifstream ifs(file, std::ios::binary);
    if (!ifs) return;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string content = ss.str();

    hash = fnv1a64(hash, key.data(), key.size());
    hash = fnv1a64(hash, content.data(), content.size());

    std::istringstream lines(content);
    std::string line;
    while (std::getline(lines, line)) {
        std::size_t pos = line.find("#include");
        if (pos == std::string::npos) continue;
        std::size_t q0 = line.find('"', pos + 8);
        if (q0 == std::string::npos) continue;
        std::size_t q1 = line.find('"', q0 + 1);
        if (q1 == std::string::npos || q1 <= q0 + 1) continue;
        std::string incName = line.substr(q0 + 1, q1 - q0 - 1);
        std::filesystem::path incPath = file.parent_path() / incName;
        if (!std::filesystem::exists(incPath)) incPath = root / incName;
        hashShaderRecursive(incPath, root, visited, hash);
    }
}

class ShaderIncluder : public glslang::TShader::Includer {
public:
    explicit ShaderIncluder(const std::filesystem::path& root) : m_root(root) {}

    IncludeResult* includeLocal(const char* headerName, const char* includerName, size_t) override {
        std::filesystem::path dir = m_root;
        if (includerName && includerName[0] != '\0') {
            std::filesystem::path incP(includerName);
            if (incP.has_parent_path()) dir = incP.parent_path();
        }
        std::filesystem::path full = dir / headerName;
        if (!std::filesystem::exists(full)) {
            full = m_root / headerName;
        }
        std::ifstream ifs(full, std::ios::binary);
        if (!ifs) return nullptr;

        std::ostringstream ss;
        ss << ifs.rdbuf();
        auto* content = new std::string(ss.str());
        return new IncludeResult(full.string(), content->data(), content->size(), content);
    }

    IncludeResult* includeSystem(const char* headerName, const char* includerName, size_t depth) override {
        return includeLocal(headerName, includerName, depth);
    }

    void releaseInclude(IncludeResult* result) override {
        if (result) {
            delete static_cast<std::string*>(result->userData);
            delete result;
        }
    }

private:
    std::filesystem::path m_root;
};

static int g_glslangRefCount = 0;

ShaderCompiler::ShaderCompiler() {
    if (g_glslangRefCount++ == 0) {
        glslang::InitializeProcess();
    }
    m_shaderDir = locateShaderDir();
}

ShaderCompiler::~ShaderCompiler() {
    if (--g_glslangRefCount == 0) {
        glslang::FinalizeProcess();
    }
}

std::filesystem::path ShaderCompiler::locateShaderDir() {
    std::filesystem::path cwdShaders = std::filesystem::current_path() / "shaders";
    if (std::filesystem::exists(cwdShaders)) return cwdShaders;
#ifdef AETHER_SHADER_DIR
    std::filesystem::path defShaders(AETHER_SHADER_DIR);
    if (std::filesystem::exists(defShaders)) return defShaders;
#endif
    return cwdShaders;
}

static EShLanguage toGlslangStage(VkShaderStageFlagBits stage) {
    switch (stage) {
        case VK_SHADER_STAGE_COMPUTE_BIT:      return EShLangCompute;
        case VK_SHADER_STAGE_RAYGEN_BIT_KHR:   return EShLangRayGen;
        case VK_SHADER_STAGE_ANY_HIT_BIT_KHR:  return EShLangAnyHit;
        case VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR: return EShLangClosestHit;
        case VK_SHADER_STAGE_MISS_BIT_KHR:     return EShLangMiss;
        case VK_SHADER_STAGE_VERTEX_BIT:       return EShLangVertex;
        case VK_SHADER_STAGE_FRAGMENT_BIT:     return EShLangFragment;
        default:                               return EShLangCompute;
    }
}

u64 ShaderCompiler::computeShaderHash(const std::string& filename, VkShaderStageFlagBits stage) const {
    std::filesystem::path fullPath = m_shaderDir / filename;
    u64 contentHash = 14695981039346656037ull;
    const char* versionSalt = "AETHER_SPV_V1_VK13_SPV16";
    contentHash = fnv1a64(contentHash, versionSalt, std::strlen(versionSalt));
    u32 stageTag = static_cast<u32>(stage);
    contentHash = fnv1a64(contentHash, &stageTag, sizeof(stageTag));
    std::unordered_set<std::string> visited;
    hashShaderRecursive(fullPath, m_shaderDir, visited, contentHash);
    return contentHash;
}

bool ShaderCompiler::compileToSpirv(const std::string& filename, VkShaderStageFlagBits stage, std::vector<u32>& outSpirv, std::string& outError) const {
    const EShLanguage lang = toGlslangStage(stage);
    std::filesystem::path fullPath = m_shaderDir / filename;
    std::ifstream ifs(fullPath, std::ios::binary);
    if (!ifs) {
        outError = "Cannot open shader file: " + fullPath.string();
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string source = ss.str();

    // Content-addressed disk SPIR-V cache (tracks main shader + all recursive #include headers + stage)
    const u64 contentHash = computeShaderHash(filename, stage);
    std::ostringstream hexHash;
    hexHash << std::hex << std::setfill('0') << std::setw(16) << contentHash;
    std::filesystem::path cacheDir = m_shaderDir / ".cache";
    std::filesystem::path cachePath = cacheDir / (filename + "." + hexHash.str() + ".spv");

    if (std::filesystem::exists(cachePath)) {
        std::ifstream cfs(cachePath, std::ios::binary | std::ios::ate);
        if (cfs) {
            std::streamsize sz = cfs.tellg();
            if (sz >= 20 && (sz % 4 == 0)) {
                cfs.seekg(0, std::ios::beg);
                outSpirv.resize(static_cast<std::size_t>(sz / 4));
                if (cfs.read(reinterpret_cast<char*>(outSpirv.data()), sz) && outSpirv[0] == 0x07230203u) {
                    return true;
                }
            }
        }
    }

    glslang::TShader shader(lang);
    std::string fullPathStr = fullPath.string();
    const char* srcPtr = source.c_str();
    const char* namePtr = fullPathStr.c_str();
    int len = static_cast<int>(source.size());
    shader.setStringsWithLengthsAndNames(&srcPtr, &len, &namePtr, 1);
    shader.setEnvInput(glslang::EShSourceGlsl, lang, glslang::EShClientVulkan, 130);
    shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_3);
    shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_6);

    ShaderIncluder includer(m_shaderDir);
    const TBuiltInResource* res = GetDefaultResources();
    EShMessages msgs = static_cast<EShMessages>(EShMsgSpvRules | EShMsgVulkanRules);

    if (!shader.parse(res, 460, false, msgs, includer)) {
        outError = std::string("GLSL parse error in ") + filename + ":\n" + shader.getInfoLog() + "\n" + shader.getInfoDebugLog();
        return false;
    }

    glslang::TProgram program;
    program.addShader(&shader);
    if (!program.link(msgs)) {
        outError = std::string("GLSL link error in ") + filename + ":\n" + program.getInfoLog() + "\n" + program.getInfoDebugLog();
        return false;
    }

    outSpirv.clear();
    glslang::SpvOptions spvOpts{};
    spvOpts.generateDebugInfo = false;
    spvOpts.disableOptimizer = false;
    glslang::GlslangToSpv(*program.getIntermediate(lang), outSpirv, &spvOpts);

    if (!outSpirv.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(cacheDir, ec);
        std::filesystem::path tmpPath = cachePath;
        tmpPath += "." + std::to_string(reinterpret_cast<std::uintptr_t>(&outSpirv)) + ".tmp";
        std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
        if (ofs) {
            ofs.write(reinterpret_cast<const char*>(outSpirv.data()),
                      static_cast<std::streamsize>(outSpirv.size() * sizeof(u32)));
            ofs.close();
            std::filesystem::rename(tmpPath, cachePath, ec);
            if (ec) {
                std::filesystem::remove(tmpPath, ec);
            }
        }
        // Prune stale older .spv hashes for this shader so .cache/ stays clean
        const std::string prefix = filename + ".";
        for (const auto& entry : std::filesystem::directory_iterator(cacheDir, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            std::string ename = entry.path().filename().string();
            if (ename.size() > prefix.size() + 4 &&
                ename.compare(0, prefix.size(), prefix) == 0 &&
                ename.compare(ename.size() - 4, 4, ".spv") == 0 &&
                entry.path() != cachePath) {
                std::filesystem::remove(entry.path(), ec);
            }
        }
    }
    return !outSpirv.empty();
}

VkShaderModule ShaderCompiler::createShaderModule(VkDevice device, const std::string& filename, VkShaderStageFlagBits stage) const {
    std::vector<u32> spv;
    std::string err;
    if (!compileToSpirv(filename, stage, spv, err)) {
        AETHER_ERROR("Shader", "%s", err.c_str());
        return VK_NULL_HANDLE;
    }

    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size() * sizeof(u32);
    smci.pCode = spv.data();

    VkShaderModule mod = VK_NULL_HANDLE;
    AETHER_CHECK_VK(vkCreateShaderModule(device, &smci, nullptr, &mod));
    return mod;
}

} // namespace aether
