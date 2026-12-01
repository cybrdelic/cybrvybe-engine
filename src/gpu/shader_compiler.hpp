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

    bool compileComputeToSpirv(const std::string& filename, std::vector<u32>& outSpirv, std::string& outError) const;
    VkShaderModule createComputeShaderModule(VkDevice device, const std::string& filename) const;

    static std::filesystem::path locateShaderDir();

private:
    std::filesystem::path m_shaderDir;
};

} // namespace aether
