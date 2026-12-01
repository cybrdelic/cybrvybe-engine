#include "gpu/shader_compiler.hpp"
#include "core/log.hpp"

#include <glslang/Public/ShaderLang.h>
#include <glslang/Public/ResourceLimits.h>
#include <SPIRV/GlslangToSpv.h>

#include <fstream>
#include <sstream>

namespace aether {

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

bool ShaderCompiler::compileComputeToSpirv(const std::string& filename, std::vector<u32>& outSpirv, std::string& outError) const {
    std::filesystem::path fullPath = m_shaderDir / filename;
    std::ifstream ifs(fullPath, std::ios::binary);
    if (!ifs) {
        outError = "Cannot open shader file: " + fullPath.string();
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string source = ss.str();

    glslang::TShader shader(EShLangCompute);
    std::string fullPathStr = fullPath.string();
    const char* srcPtr = source.c_str();
    const char* namePtr = fullPathStr.c_str();
    int len = static_cast<int>(source.size());
    shader.setStringsWithLengthsAndNames(&srcPtr, &len, &namePtr, 1);
    shader.setEnvInput(glslang::EShSourceGlsl, EShLangCompute, glslang::EShClientVulkan, 130);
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
    glslang::GlslangToSpv(*program.getIntermediate(EShLangCompute), outSpirv, &spvOpts);
    return !outSpirv.empty();
}

VkShaderModule ShaderCompiler::createComputeShaderModule(VkDevice device, const std::string& filename) const {
    std::vector<u32> spv;
    std::string err;
    if (!compileComputeToSpirv(filename, spv, err)) {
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
