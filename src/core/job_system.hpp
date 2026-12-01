#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace aether {

class JobSystem {
public:
    explicit JobSystem(std::size_t threadCount = 0);
    ~JobSystem();

    JobSystem(const JobSystem&) = delete;
    JobSystem& operator=(const JobSystem&) = delete;

    void parallelFor(std::size_t begin, std::size_t end, const std::function<void(std::size_t)>& fn, std::size_t grainSize = 64);
    std::size_t workerCount() const { return m_workers.size(); }

private:
    struct Task {
        std::function<void()> fn;
    };

    void workerLoop();

    std::vector<std::thread> m_workers;
    std::vector<Task> m_queue;
    std::mutex m_mutex;
    std::condition_variable m_cv;
    bool m_stop = false;
};

} // namespace aether
