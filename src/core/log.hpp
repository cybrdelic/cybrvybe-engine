#pragma once

#include <string_view>
#include <cstdio>
#include <cstdlib>

namespace aether {

enum class LogLevel {
    Info,
    Warn,
    Error
};

void setLogFile(const char* path);
void logMessage(LogLevel level, std::string_view tag, const char* fmt, ...);

} // namespace aether

#define AETHER_INFO(tag, fmt, ...)  ::aether::logMessage(::aether::LogLevel::Info,  tag, fmt, ##__VA_ARGS__)
#define AETHER_WARN(tag, fmt, ...)  ::aether::logMessage(::aether::LogLevel::Warn,  tag, fmt, ##__VA_ARGS__)
#define AETHER_ERROR(tag, fmt, ...) ::aether::logMessage(::aether::LogLevel::Error, tag, fmt, ##__VA_ARGS__)

#define AETHER_CHECK_VK(expr)                                                                 \
    do {                                                                                      \
        VkResult _vk_res = (expr);                                                            \
        if (_vk_res != VK_SUCCESS) {                                                          \
            ::aether::logMessage(::aether::LogLevel::Error, "Vulkan",                         \
                "VkResult %d at %s:%d (%s)", static_cast<int>(_vk_res), __FILE__, __LINE__, #expr); \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)
