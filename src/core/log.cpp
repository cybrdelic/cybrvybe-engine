#include "core/log.hpp"

#include <chrono>
#include <cstdarg>
#include <ctime>
#include <mutex>
#ifdef _WIN32
#include <share.h>
#endif

namespace aether {

static std::mutex g_logMutex;
static std::FILE* g_logFile = nullptr;

void setLogFile(const char* path) {
    std::lock_guard lock(g_logMutex);
    if (g_logFile) {
        std::fclose(g_logFile);
        g_logFile = nullptr;
    }
    if (path && path[0] != '\0') {
#ifdef _WIN32
        g_logFile = _fsopen(path, "w", _SH_DENYNO);
#else
        g_logFile = std::fopen(path, "w");
#endif
    }
}

void logMessage(LogLevel level, std::string_view tag, const char* fmt, ...) {
    std::lock_guard lock(g_logMutex);

    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tmLocal{};
#ifdef _WIN32
    localtime_s(&tmLocal, &tt);
#else
    localtime_r(&tt, &tmLocal);
#endif

    const char* lvlStr = "INFO ";
    FILE* out = stdout;
    if (level == LogLevel::Warn) {
        lvlStr = "WARN ";
    } else if (level == LogLevel::Error) {
        lvlStr = "ERROR";
        out = stderr;
    }

    char msgBuf[4096];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(msgBuf, sizeof(msgBuf), fmt, args);
    va_end(args);

    std::fprintf(out, "[%02d:%02d:%02d][%s][%.*s] %s\n",
        tmLocal.tm_hour, tmLocal.tm_min, tmLocal.tm_sec,
        lvlStr, static_cast<int>(tag.size()), tag.data(), msgBuf);
    std::fflush(out);

    if (g_logFile) {
        std::fprintf(g_logFile, "[%02d:%02d:%02d][%s][%.*s] %s\n",
            tmLocal.tm_hour, tmLocal.tm_min, tmLocal.tm_sec,
            lvlStr, static_cast<int>(tag.size()), tag.data(), msgBuf);
        std::fflush(g_logFile);
    }
}

} // namespace aether
