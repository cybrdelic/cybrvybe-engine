#pragma once
#include "gameplay/live_rules.hpp"
#include "core/log.hpp"
#include <chrono>
#include <filesystem>
#include <cmath>
#ifdef _WIN32
#include <windows.h>
#endif

namespace aether::play {
class LivePlay {
    using Clock = std::chrono::steady_clock;
    Clock::time_point next{};
    Apply apply = nullptr;
#ifdef _WIN32
    HMODULE module = nullptr;
    std::filesystem::path shadow;
    std::filesystem::file_time_type seen{}, sourceTime{};
    unsigned serial = 0;
    HANDLE builder = nullptr;
    bool pending = false;
    static void release(HMODULE old, const std::filesystem::path& path) {
        if (!old) return;
        FreeLibrary(old);
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    static bool valid(const Frame& f) {
        return std::isfinite(f.right + f.forward + f.yaw + f.pitch) &&
            std::hypot(f.right, f.forward) <= 1.001f && f.lookScale >= 0.f && f.lookScale <= 5.f &&
            f.arm >= 1.f && f.arm <= 9.f && f.clearance >= .06f && f.clearance <= .35f &&
            f.walk > 0.f && f.walk <= 5.f && f.sprint >= f.walk && f.sprint <= 10.f &&
            f.rumble >= 0.f && f.rumble <= 1.f;
    }
#endif
public:
    LivePlay() = default;
    LivePlay(const LivePlay&) = delete;
    LivePlay& operator=(const LivePlay&) = delete;
    ~LivePlay() {
#ifdef _WIN32
        if (builder) CloseHandle(builder);
        release(module, shadow);
#endif
    }
    void poll(const std::filesystem::path& project, bool build = true) {
#ifdef _WIN32
        if (Clock::now() < next) return;
        next = Clock::now() + std::chrono::milliseconds(400);
        namespace fs = std::filesystem;
        const auto folder = project / "build-fast" / "gameplay";
        const auto dll = folder / "street_play.dll";
        std::error_code ec;
        const auto stamp = fs::last_write_time(dll, ec);
        const bool exists = !ec;
        const auto src = fs::last_write_time(project / "src/gameplay/live_rules.cpp", ec);
        if (build && !ec && src != sourceTime) {
            sourceTime = src;
            pending = !exists || src > stamp;
        }
        if (builder && WaitForSingleObject(builder, 0) == WAIT_OBJECT_0) {
            DWORD result = 0;
            GetExitCodeProcess(builder, &result);
            CloseHandle(builder);
            builder = nullptr;
            if (result) AETHER_WARN("Play", "Build failed. Keeping previous rules. See build-fast/gameplay/build.log");
        }
        if (pending && !builder) {
            pending = false;
            STARTUPINFOW si{sizeof(si)};
            PROCESS_INFORMATION pi{};
            auto cmd = L"python.exe \"" + (project / "scripts/build_play.py").wstring() + L"\"";
            if (CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                               nullptr, project.c_str(), &si, &pi)) {
                builder = pi.hProcess;
                CloseHandle(pi.hThread);
            } else AETHER_WARN("Play", "Could not start gameplay compiler");
        }
        if (!exists || stamp == seen) return;
        auto copy = folder / ("play-" + std::to_string(GetCurrentProcessId()) + "-" +
                              std::to_string(++serial) + ".dll");
        if (!fs::copy_file(dll, copy, fs::copy_options::overwrite_existing, ec)) return;
        auto candidate = LoadLibraryExW(copy.c_str(), nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        auto fn = candidate ? reinterpret_cast<Apply>(GetProcAddress(candidate, "streetPlayRules")) : nullptr;
        Frame probe{};
        seen = stamp;
        if (!fn || !fn(abi, &probe) || !valid(probe)) {
            if (candidate) FreeLibrary(candidate);
            fs::remove(copy, ec);
            AETHER_WARN("Play", "Rejected incompatible rules. Keeping previous version.");
            return;
        }
        auto old = module;
        auto oldPath = shadow;
        module = candidate;
        apply = fn;
        shadow = copy;
        release(old, oldPath);
        AETHER_INFO("Play", "Loaded live gameplay revision %u", serial);
#endif
    }
    Frame evaluate(Frame f, Apply fallback) const {
#ifdef _WIN32
        if (apply) {
            Frame nextFrame = f;
            if (apply(abi, &nextFrame) && valid(nextFrame)) return nextFrame;
        }
#endif
        fallback(abi, &f);
        return f;
    }
};
}
