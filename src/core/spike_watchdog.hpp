#pragma once

#include "core/engine_config.hpp"
#include "core/log.hpp"
#include "core/types.hpp"

#include <array>
#include <chrono>
#include <cstdio>

namespace aether {

// Lightweight, zero-allocation per-frame spike watchdog.
// Logs exact CPU stage attribution whenever a single frame stalls > threshold or triggers a TLAS rebuild / vkDeviceWaitIdle.
enum class FrameStageId : u8 {
    Events = 0,
    Ui,
    Controller,
    Destruction,
    Physics,
    JoltSync,
    Animation,
    GpuSync,
    TlasUpdate,
    RenderSubmit,
    Count
};

class SpikeWatchdog {
public:
    static constexpr std::size_t kStageCount = static_cast<std::size_t>(FrameStageId::Count);

    static const char* stageName(FrameStageId id) {
        switch (id) {
        case FrameStageId::Events:       return "Events";
        case FrameStageId::Ui:           return "UI";
        case FrameStageId::Controller:   return "Controller";
        case FrameStageId::Destruction:  return "Destruction";
        case FrameStageId::Physics:      return "Physics";
        case FrameStageId::JoltSync:     return "JoltSync";
        case FrameStageId::Animation:    return "Animation";
        case FrameStageId::GpuSync:      return "GpuSync";
        case FrameStageId::TlasUpdate:   return "TLAS";
        case FrameStageId::RenderSubmit: return "Render";
        default:                         return "Other";
        }
    }

    static SpikeWatchdog& instance() {
        static SpikeWatchdog s_dog;
        return s_dog;
    }

    void beginFrame() {
        m_stageMs.fill(0.0);
        m_tlasRebuildReason = nullptr;
        m_waitIdleReason = nullptr;
        m_frameStart = Clock::now();
    }

    void addStageMs(FrameStageId stage, double ms) {
        const std::size_t idx = static_cast<std::size_t>(stage);
        if (idx < kStageCount) m_stageMs[idx] += ms;
    }

    void noteTlasFullBuild(const char* reason) {
        m_tlasRebuildReason = reason ? reason : "unknown";
    }

    void noteDeviceWaitIdle(const char* reason) {
        m_waitIdleReason = reason ? reason : "unknown";
    }

    void endFrame(double gpuMs = 0.0) {
        ++m_frameCount;
        const double cpuMs = std::chrono::duration<double, std::milli>(Clock::now() - m_frameStart).count();
        const auto& diag = engineConfig().diag;
        if (!diag.spikeWatchdog || m_frameCount <= 12u) return;

        std::size_t topIdx = 0u;
        double topMs = 0.0;
        for (std::size_t i = 0; i < kStageCount; ++i) {
            if (m_stageMs[i] > topMs) {
                topMs = m_stageMs[i];
                topIdx = i;
            }
        }

        const bool frameSpike = (cpuMs >= diag.spikeFrameThresholdMs);
        const bool stageSpike = (topMs >= diag.spikeStageThresholdMs);
        const bool stallEvent = (m_waitIdleReason != nullptr) || (m_tlasRebuildReason != nullptr && cpuMs >= 16.0);
        if (!frameSpike && !stageSpike && !stallEvent) return;

        const auto now = Clock::now();
        const double sinceLastMs = std::chrono::duration<double, std::milli>(now - m_lastLogTime).count();
        if (sinceLastMs < 250.0 && m_waitIdleReason == nullptr) {
            ++m_suppressed;
            return;
        }
        m_lastLogTime = now;

        char extra[160]{};
        int off = 0;
        if (m_tlasRebuildReason) {
            off += std::snprintf(extra + off, sizeof(extra) - off, " TLAS=BUILD(%s)", m_tlasRebuildReason);
        }
        if (m_waitIdleReason) {
            off += std::snprintf(extra + off, sizeof(extra) - off, " WaitIdle(%s)", m_waitIdleReason);
        }
        if (m_suppressed > 0u) {
            off += std::snprintf(extra + off, sizeof(extra) - off, " [+%u suppressed]", m_suppressed);
            m_suppressed = 0u;
        }

        AETHER_WARN("Spike", "frame#%llu cpu=%.1fms gpu=%.1fms top=%s(%.1fms) phys=%.1f destr=%.1f jolt=%.1f tlas=%.1f%s",
                    static_cast<unsigned long long>(m_frameCount), cpuMs, gpuMs,
                    stageName(static_cast<FrameStageId>(topIdx)), topMs,
                    m_stageMs[static_cast<std::size_t>(FrameStageId::Physics)],
                    m_stageMs[static_cast<std::size_t>(FrameStageId::Destruction)],
                    m_stageMs[static_cast<std::size_t>(FrameStageId::JoltSync)],
                    m_stageMs[static_cast<std::size_t>(FrameStageId::TlasUpdate)],
                    extra);
    }

    struct ScopedStage {
        FrameStageId id;
        std::chrono::steady_clock::time_point t0;
        explicit ScopedStage(FrameStageId s) : id(s), t0(std::chrono::steady_clock::now()) {}
        ~ScopedStage() {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            SpikeWatchdog::instance().addStageMs(id, ms);
        }
    };

private:
    using Clock = std::chrono::steady_clock;
    std::array<double, kStageCount> m_stageMs{};
    Clock::time_point m_frameStart{};
    Clock::time_point m_lastLogTime{};
    u64 m_frameCount = 0u;
    u32 m_suppressed = 0u;
    const char* m_tlasRebuildReason = nullptr;
    const char* m_waitIdleReason = nullptr;
};

} // namespace aether
