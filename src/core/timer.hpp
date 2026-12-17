#pragma once

#include <chrono>

namespace aether {

// Keep the coastal world, character and weather on one timeline. Pay short
// hitches back at up to 25% extra elapsed time. A long pause is a discontinuity.
struct StreetTime {
    double pending=0;
    float consume(double seconds) {
        if(!(seconds>0)){ pending=0; return 0; }
        // At most two fixed 50 Hz solves even after a cold pipeline stall.
        // Keep short hitches as debt, discard suspended-window time.
        if(seconds>.25){ pending=0; return .02f; }
        double available=seconds+pending;
        double step=available<.04?available:.04;
        // Avoid triggering another two-tick frame while already over budget.
        const double repay=seconds<.018 ? .002 : (seconds<.035 ? .001 : 0.);
        if(step>seconds+repay)step=seconds+repay;
        pending=available-step;
        if(pending>.20)pending=.20;
        return static_cast<float>(step);
    }
};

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
        m_wallDt=raw;
        if (raw > 0.1) raw = 0.1;
        m_dt = static_cast<float>(raw);
        float instFps = 1.0f / m_dt;
        m_smoothedFps = m_smoothedFps * 0.92f + instFps * 0.08f;
        return m_dt;
    }

    double wallDt() const { return m_wallDt; }
    float dt() const { return m_dt; }
    float fps() const { return m_smoothedFps; }
    double elapsed() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - m_start).count();
    }

private:
    double m_wallDt=0;
    TimePoint m_start{};
    TimePoint m_last{};
    float m_dt = 0.016f;
    float m_smoothedFps = 60.0f;
};

} // namespace aether
