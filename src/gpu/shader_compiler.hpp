#pragma once

#include <volk.h>
#include "core/types.hpp"
#include <filesystem>
#include <string>
#include <vector>

namespace aether {

class ShaderCompiler {
public:
    ShaderCompiler();
    ~ShaderCompiler();

    void setShaderDir(const std::filesystem::path& dir) { m_shaderDir = dir; }
    const std::filesystem::path& shaderDir() const { return m_shaderDir; }
    void addWorldShaderDir(const std::filesystem::path& dir);
    const std::vector<std::filesystem::path>& worldShaderDirs() const { return m_worldShaderDirs; }
    std::filesystem::path resolveShaderPath(const std::string& filename) const;

    u64 computeShaderHash(const std::string& filename, VkShaderStageFlagBits stage, bool enableNvSer = false) const;
    bool compileToSpirv(const std::string& filename, VkShaderStageFlagBits stage, std::vector<u32>& outSpirv, std::string& outError, bool enableNvSer = false) const;
    VkShaderModule createShaderModule(VkDevice device, const std::string& filename, VkShaderStageFlagBits stage, bool enableNvSer = false) const;

    bool compileComputeToSpirv(const std::string& filename, std::vector<u32>& outSpirv, std::string& outError) const {
        return compileToSpirv(filename, VK_SHADER_STAGE_COMPUTE_BIT, outSpirv, outError);
    }
    VkShaderModule createComputeShaderModule(VkDevice device, const std::string& filename) const {
        return createShaderModule(device, filename, VK_SHADER_STAGE_COMPUTE_BIT);
    }

    static std::filesystem::path locateShaderDir();

private:
    std::filesystem::path m_shaderDir;
    std::vector<std::filesystem::path> m_worldShaderDirs;
};

} // namespace aether
