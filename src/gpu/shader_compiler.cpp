#include "gpu/shader_compiler.hpp"
#include "core/log.hpp"

#include <glslang/Public/ShaderLang.h>
#include <glslang/Public/ResourceLimits.h>
#include <SPIRV/GlslangToSpv.h>

#include <atomic>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#ifdef _WIN32
#include <windows.h>
#endif

namespace aether {

static u64 fnv1a64(u64 h, const void* data, std::size_t len) {
    const auto* p = static_cast<const u8*>(data);
    for (std::size_t i = 0; i < len; ++i) {
        h ^= static_cast<u64>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

struct CachedShaderSource {
    std::string canon;
    std::string relativeName;
    std::string content;
    std::vector<std::string> includes;
    std::chrono::steady_clock::time_point fetchedAt{};
};

static std::mutex g_shaderSourceCacheMutex;
static std::unordered_map<std::string, std::shared_ptr<const CachedShaderSource>> g_shaderSourceCache;

static std::shared_ptr<const CachedShaderSource> loadCachedShaderSource(
    const std::filesystem::path& file, const std::filesystem::path& root) {
    const std::string lookupKey = file.lexically_normal().string();
    const auto now = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(g_shaderSourceCacheMutex);
        auto it = g_shaderSourceCache.find(lookupKey);
        if (it != g_shaderSourceCache.end() &&
            std::chrono::duration_cast<std::chrono::milliseconds>(now - it->second->fetchedAt).count() < 500) {
            return it->second;
        }
    }

    std::ifstream ifs(file, std::ios::binary);
    if (!ifs) return nullptr;
    std::ostringstream ss;
    ss << ifs.rdbuf();

    auto entry = std::make_shared<CachedShaderSource>();
    entry->content = ss.str();
    std::error_code ec;
    std::filesystem::path canon = std::filesystem::weakly_canonical(file, ec);
    entry->canon = ec ? lookupKey : canon.string();
    const auto relative = std::filesystem::relative(canon, root, ec);
    entry->relativeName = ec ? entry->canon : relative.generic_string();
    entry->fetchedAt = now;

    std::istringstream lines(entry->content);
    std::string line;
    while (std::getline(lines, line)) {
        std::size_t pos = line.find("#include");
        if (pos == std::string::npos) continue;
        std::size_t q0 = line.find('"', pos + 8);
        if (q0 == std::string::npos) continue;
        std::size_t q1 = line.find('"', q0 + 1);
        if (q1 == std::string::npos || q1 <= q0 + 1) continue;
        entry->includes.push_back(line.substr(q0 + 1, q1 - q0 - 1));
    }

    std::lock_guard<std::mutex> lk(g_shaderSourceCacheMutex);
    g_shaderSourceCache[lookupKey] = entry;
    return entry;
}

static void hashShaderRecursive(const std::filesystem::path& file, const std::filesystem::path& root,
                                const std::vector<std::filesystem::path>& extraDirs,
                                std::unordered_set<std::string>& visited, u64& hash) {
    auto entry = loadCachedShaderSource(file, root);
    if (!entry) return;
    if (!visited.insert(entry->canon).second) return;

    // Identity depends on the logical include tree, never the private
    // session path. Keep canonical paths only for recursive cycle detection.
    const u64 nameBytes = entry->relativeName.size(), sourceBytes = entry->content.size();
    hash = fnv1a64(hash, &nameBytes, sizeof nameBytes);
    hash = fnv1a64(hash, entry->relativeName.data(), entry->relativeName.size());
    hash = fnv1a64(hash, &sourceBytes, sizeof sourceBytes);
    hash = fnv1a64(hash, entry->content.data(), entry->content.size());

    for (const auto& incName : entry->includes) {
        std::filesystem::path incPath = file.parent_path() / incName;
        auto incEntry = loadCachedShaderSource(incPath, root);
        if (!incEntry) {
            for (const auto& extra : extraDirs) {
                std::filesystem::path cand = extra / incName;
                if (auto e = loadCachedShaderSource(cand, extra)) {
                    incPath = cand;
                    incEntry = std::move(e);
                    break;
                }
            }
        }
        if (!incEntry) incPath = root / incName;
        hashShaderRecursive(incPath, root, extraDirs, visited, hash);
    }
}

class ShaderIncluder : public glslang::TShader::Includer {
public:
    ShaderIncluder(const std::filesystem::path& root, const std::vector<std::filesystem::path>& extraDirs)
        : m_root(root), m_extraDirs(extraDirs) {}

    IncludeResult* includeLocal(const char* headerName, const char* includerName, size_t) override {
        std::filesystem::path dir = m_root;
        if (includerName && includerName[0] != '\0') {
            std::filesystem::path incP(includerName);
            if (incP.has_parent_path()) dir = m_root / incP.parent_path();
        }
        std::filesystem::path full = dir / headerName;
        std::filesystem::path baseRoot = m_root;
        auto entry = loadCachedShaderSource(full, m_root);
        if (!entry) {
            for (const auto& extra : m_extraDirs) {
                std::filesystem::path cand = extra / headerName;
                if (auto e = loadCachedShaderSource(cand, extra)) {
                    full = cand;
                    baseRoot = extra;
                    entry = std::move(e);
                    break;
                }
            }
        }
        if (!entry) {
            full = m_root / headerName;
            baseRoot = m_root;
            entry = loadCachedShaderSource(full, m_root);
        }
        if (!entry) return nullptr;

        auto* holder = new std::shared_ptr<const CachedShaderSource>(std::move(entry));
        return new IncludeResult(full.lexically_relative(baseRoot).generic_string(), (*holder)->content.data(), (*holder)->content.size(), holder);
    }

    IncludeResult* includeSystem(const char* headerName, const char* includerName, size_t depth) override {
        return includeLocal(headerName, includerName, depth);
    }

    void releaseInclude(IncludeResult* result) override {
        if (result) {
            delete static_cast<std::shared_ptr<const CachedShaderSource>*>(result->userData);
            delete result;
        }
    }

private:
    std::filesystem::path m_root;
    std::vector<std::filesystem::path> m_extraDirs;
};

static std::atomic<int> g_glslangRefCount{0};
static std::mutex g_glslangInitMutex;
static std::mutex g_spvCacheMutex;

ShaderCompiler::ShaderCompiler() {
    {
        std::lock_guard<std::mutex> lk(g_glslangInitMutex);
        if (g_glslangRefCount.fetch_add(1) == 0) {
            glslang::InitializeProcess();
        }
    }
    m_shaderDir = locateShaderDir();
}

ShaderCompiler::~ShaderCompiler() {
    std::lock_guard<std::mutex> lk(g_glslangInitMutex);
    if (g_glslangRefCount.fetch_sub(1) == 1) {
        glslang::FinalizeProcess();
    }
}

std::filesystem::path ShaderCompiler::locateShaderDir() {
    std::error_code ec;
    std::filesystem::path cwdShaders = std::filesystem::current_path(ec) / "shaders";
    if (std::filesystem::exists(cwdShaders / "common.glsl", ec)) return cwdShaders;
#ifdef _WIN32
    wchar_t exeBuf[MAX_PATH]{};
    DWORD len = GetModuleFileNameW(nullptr, exeBuf, MAX_PATH);
    if (len > 0 && len < MAX_PATH) {
        std::filesystem::path exeShaders = std::filesystem::path(exeBuf).parent_path() / "shaders";
        if (std::filesystem::exists(exeShaders / "common.glsl", ec)) return exeShaders;
    }
#endif
#ifdef AETHER_SHADER_DIR
    std::filesystem::path defShaders(AETHER_SHADER_DIR);
    if (std::filesystem::exists(defShaders / "common.glsl", ec)) return defShaders;
#endif
    if (std::filesystem::exists(cwdShaders, ec)) return cwdShaders;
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

void ShaderCompiler::addWorldShaderDir(const std::filesystem::path& dir) {
    if (dir.empty()) return;
    std::error_code ec;
    const auto norm = std::filesystem::weakly_canonical(dir, ec);
    const auto& key = ec ? dir : norm;
    for (const auto& existing : m_worldShaderDirs) {
        if (existing == key) return;
    }
    m_worldShaderDirs.push_back(key);
}

std::filesystem::path ShaderCompiler::resolveShaderPath(const std::string& filename) const {
    std::error_code ec;
    for (auto it = m_worldShaderDirs.rbegin(); it != m_worldShaderDirs.rend(); ++it) {
        std::filesystem::path cand = *it / filename;
        if (std::filesystem::is_regular_file(cand, ec)) return cand;
    }
    return m_shaderDir / filename;
}

u64 ShaderCompiler::computeShaderHash(const std::string& filename, VkShaderStageFlagBits stage, bool enableNvSer) const {
    std::filesystem::path fullPath = resolveShaderPath(filename);
    u64 contentHash = 14695981039346656037ull;
    const char* versionSalt = "AETHER_SPV_V3_VK13_SPV16_SER";
    contentHash = fnv1a64(contentHash, versionSalt, std::strlen(versionSalt));
    u32 stageTag = static_cast<u32>(stage);
    contentHash = fnv1a64(contentHash, &stageTag, sizeof(stageTag));
    const u8 serByte = (enableNvSer && stage == VK_SHADER_STAGE_RAYGEN_BIT_KHR) ? 1u : 0u;
    contentHash = fnv1a64(contentHash, &serByte, sizeof(serByte));
    std::unordered_set<std::string> visited;
    hashShaderRecursive(fullPath, m_shaderDir, m_worldShaderDirs, visited, contentHash);
    return contentHash;
}

bool ShaderCompiler::compileToSpirv(const std::string& filename, VkShaderStageFlagBits stage, std::vector<u32>& outSpirv, std::string& outError, bool enableNvSer) const {
    const EShLanguage lang = toGlslangStage(stage);
    std::filesystem::path fullPath = resolveShaderPath(filename);
    auto entry = loadCachedShaderSource(fullPath, m_shaderDir);
    if (!entry) {
        outError = "Cannot open shader file: " + fullPath.string();
        return false;
    }
    const std::string& source = entry->content;

    // Content-addressed disk SPIR-V cache (tracks main shader + all recursive #include headers + stage + SER macro)
    const u64 contentHash = computeShaderHash(filename, stage, enableNvSer);
    std::ostringstream hexHash;
    hexHash << std::hex << std::setfill('0') << std::setw(16) << contentHash;
    std::filesystem::path cacheDir = m_shaderDir / ".cache";
    // SER and ordinary ray generation modules coexist. Compiling one
    // variant used to evict the other in the same self-test.
    const std::string prefix = filename + (enableNvSer && stage == VK_SHADER_STAGE_RAYGEN_BIT_KHR ? ".ser." : ".base.");
    const std::string cacheFile = prefix + hexHash.str() + ".spv";
    std::filesystem::path cachePath = cacheDir / cacheFile;

    auto tryLoadCachedSpv = [&](const std::filesystem::path& p) -> bool {
        std::error_code ec;
        if (!std::filesystem::exists(p, ec)) return false;
        std::ifstream cfs(p, std::ios::binary | std::ios::ate);
        if (!cfs) return false;
        std::streamsize sz = cfs.tellg();
        if (sz >= 20 && (sz % 4 == 0)) {
            cfs.seekg(0, std::ios::beg);
            outSpirv.resize(static_cast<std::size_t>(sz / 4));
            if (cfs.read(reinterpret_cast<char*>(outSpirv.data()), sz) && outSpirv[0] == 0x07230203u) {
                return true;
            }
        }
        outSpirv.clear();
        return false;
    };

    if (tryLoadCachedSpv(cachePath)) {
        return true;
    }
#ifdef AETHER_SHADER_DIR
    {
        std::filesystem::path repoCachePath = std::filesystem::path(AETHER_SHADER_DIR) / ".cache" / cacheFile;
        if (repoCachePath != cachePath && tryLoadCachedSpv(repoCachePath)) {
            return true;
        }
    }
#endif

    glslang::TShader shader(lang);
    std::string fullPathStr = std::filesystem::path(filename).generic_string();
    const char* srcPtr = source.c_str();
    const char* namePtr = fullPathStr.c_str();
    int len = static_cast<int>(source.size());
    shader.setStringsWithLengthsAndNames(&srcPtr, &len, &namePtr, 1);
    if (enableNvSer && stage == VK_SHADER_STAGE_RAYGEN_BIT_KHR) {
        shader.setPreamble("#define AETHER_USE_NV_SER 1\n");
    }
    shader.setEnvInput(glslang::EShSourceGlsl, lang, glslang::EShClientVulkan, 130);
    shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_3);
    shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_6);

    ShaderIncluder includer(m_shaderDir, m_worldShaderDirs);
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
        std::lock_guard<std::mutex> lk(g_spvCacheMutex);
        std::filesystem::create_directories(cacheDir, ec);
        std::filesystem::path tmpPath = cachePath;
        tmpPath += "." + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())) + ".tmp";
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
        for (const auto& dirEntry : std::filesystem::directory_iterator(cacheDir, ec)) {
            if (!dirEntry.is_regular_file(ec)) continue;
            std::string ename = dirEntry.path().filename().string();
            if (ename.size() > prefix.size() + 4 &&
                ename.compare(0, prefix.size(), prefix) == 0 &&
                ename.compare(ename.size() - 4, 4, ".spv") == 0 &&
                dirEntry.path() != cachePath) {
                std::filesystem::remove(dirEntry.path(), ec);
            }
        }
    }
    return !outSpirv.empty();
}

VkShaderModule ShaderCompiler::createShaderModule(VkDevice device, const std::string& filename, VkShaderStageFlagBits stage, bool enableNvSer) const {
    std::vector<u32> spv;
    std::string err;
    if (!compileToSpirv(filename, stage, spv, err, enableNvSer)) {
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
