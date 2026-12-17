#pragma once
#include <condition_variable>
#include <future>
#include <mutex>
#include <thread>

namespace aether {
// A single producer and at most one pending simulation. Never queue frames
// behind a slow collision. Join before any consumer observes the new world.
class VehicleWorker {
    std::mutex lock;
    std::condition_variable ready;
    std::packaged_task<void()> job;
    bool done=false;
    std::thread thread;
public:
    VehicleWorker():thread([this]{
        for(;;){
            std::unique_lock guard(lock);
            ready.wait(guard,[&]{return done || job.valid();});
            if(!job.valid())return;
            auto work=std::move(job);
            guard.unlock();
            work();
        }
    }){}
    ~VehicleWorker(){
        {std::lock_guard guard(lock);done=true;}
        ready.notify_one();
        thread.join();
    }
    template<class Sim,class Local> static void step(Sim&& simulation,Local&& independent,bool async){
        if(!async){independent();simulation();return;}
        static VehicleWorker lane;
        std::packaged_task<void()> work(std::forward<Sim>(simulation));
        auto completion=work.get_future();
        {
            std::lock_guard guard(lane.lock);
            lane.job=std::move(work);
        }
        lane.ready.notify_one();
        try{independent();}catch(...){completion.wait();throw;}
        completion.get();
    }
};
}
