#pragma once

#include <chrono>

namespace aether {

class Clock {
public:
    using TimePoint = std::chrono::steady_clock::time_point;

    Clock() { reset(); }

    void reset() {
        m_start = std::chrono::steady_clock::now();
        m_last = m_start;
        m_dt = 0.016f;
        m_smoothedFps = 60.0f;
    }

    float tick() {
        TimePoint now = std::chrono::steady_clock::now();
        double raw = std::chrono::duration<double>(now - m_last).count();
        m_last = now;
        if (raw < 0.0001) raw = 0.0001;
        if (raw > 0.1) raw = 0.1;
        m_dt = static_cast<float>(raw);
        float instFps = 1.0f / m_dt;
        m_smoothedFps = m_smoothedFps * 0.92f + instFps * 0.08f;
        return m_dt;
    }

    float dt() const { return m_dt; }
    float fps() const { return m_smoothedFps; }
    double elapsed() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - m_start).count();
    }

private:
    TimePoint m_start{};
    TimePoint m_last{};
    float m_dt = 0.016f;
    float m_smoothedFps = 60.0f;
};

} // namespace aether
