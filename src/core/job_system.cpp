#include "core/job_system.hpp"

#include <algorithm>

namespace aether {

JobSystem::JobSystem(std::size_t threadCount) {
    if (threadCount == 0) {
        std::size_t hw = std::thread::hardware_concurrency();
        threadCount = hw > 1 ? hw - 1 : 1;
    }
    m_workers.reserve(threadCount);
    for (std::size_t i = 0; i < threadCount; ++i) {
        m_workers.emplace_back([this]() { workerLoop(); });
    }
}

JobSystem::~JobSystem() {
    {
        std::lock_guard lock(m_mutex);
        m_stop = true;
    }
    m_cv.notify_all();
    for (auto& w : m_workers) {
        if (w.joinable()) w.join();
    }
}

void JobSystem::workerLoop() {
    for (;;) {
        Task task;
        {
            std::unique_lock lock(m_mutex);
            m_cv.wait(lock, [this]() { return m_stop || !m_queue.empty(); });
            if (m_stop && m_queue.empty()) return;
            task = std::move(m_queue.back());
            m_queue.pop_back();
        }
        task.fn();
    }
}

void JobSystem::parallelFor(std::size_t begin, std::size_t end, const std::function<void(std::size_t)>& fn, std::size_t grainSize) {
    if (end <= begin) return;
    std::size_t total = end - begin;
    if (total <= grainSize || m_workers.empty()) {
        for (std::size_t i = begin; i < end; ++i) fn(i);
        return;
    }

    std::size_t chunks = (total + grainSize - 1) / grainSize;
    std::atomic<std::size_t> remaining{chunks};
    std::mutex doneMutex;
    std::condition_variable doneCv;

    {
        std::lock_guard lock(m_mutex);
        for (std::size_t c = 0; c < chunks; ++c) {
            std::size_t cBegin = begin + c * grainSize;
            std::size_t cEnd = std::min(end, cBegin + grainSize);
            m_queue.push_back(Task{[cBegin, cEnd, &fn, &remaining, &doneMutex, &doneCv]() {
                for (std::size_t i = cBegin; i < cEnd; ++i) {
                    fn(i);
                }
                if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard lk(doneMutex);
                    doneCv.notify_one();
                }
            }});
        }
    }
    m_cv.notify_all();

    std::unique_lock lock(doneMutex);
    doneCv.wait(lock, [&remaining]() { return remaining.load(std::memory_order_acquire) == 0; });
}

} // namespace aether
