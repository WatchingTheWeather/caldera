// include/basalt/core/window_sync.hpp - the blocking CUDA waits of the decode path with their window clocks on:
// a model's own syncs and graph replays go through these so their time lands in the same parts the shared driver
// code times (window_clock.hpp).  Replay/host-side calls only: none of these may run inside a graph capture, the
// rule every Timer already carries.  Never wrap a call that is already timed: the two Timers would count the same
// span twice (examples that carry their own clocks: CapturedGraph::launch / wait_ms, PeerExperts::read_wait /
// read_until, the pool's finish/run, and the batch driver's syncs).
#pragma once

#include "basalt/gpu/runtime.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/core/window_clock.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <string_view>
#include <thread>

namespace basalt::core::window_sync {

/// Deadline for the blocking waits below, on gfx103x and gfx1010 (the arches whose SDMA copy ring wedges): a wedged
/// copy never signals, and an unbounded synchronize turns it into a multi-minute stall killed by the
/// server's silence watchdog. Poll with a deadline instead; on expiry end through the watchdog path
/// (kStallExit) so the server restarts the engine promptly. Other targets keep the plain synchronize.
/// The poll spins for the first 2 ms (healthy decode syncs complete there) and then backs off to 200 us
/// sleeps, so the per-step hot path adds no wakeup latency. BASALT_SYNC_TIMEOUT_S overrides the deadline
/// in seconds (0 = unbounded). Long prefill passes do not synchronize through here.
inline long sync_timeout_s() {
    static const long v = []() {
        const char* e = std::getenv("BASALT_SYNC_TIMEOUT_S");
        return e ? std::atol(e) : 120;
    }();
    return v;
}
inline bool sync_is_gfx103x() {
#if defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
    static std::atomic<int> known[64];
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        hipDeviceProp_t prop{};
        v = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
             (std::string_view(prop.gcnArchName).rfind("gfx103", 0) == 0 || std::string_view(prop.gcnArchName).rfind("gfx1010", 0) == 0))
                ? 1
                : -1;
        if (v < 0) (void) cudaGetLastError();
        known[dev].store(v, std::memory_order_release);
    }
    return v > 0;
#else
    return false;
#endif
}
inline cudaError_t sync_stream_deadline(cudaStream_t s) {
    const long limit = sync_is_gfx103x() ? sync_timeout_s() : 0;
    if (limit <= 0) return cudaStreamSynchronize(s);
    const auto start = std::chrono::steady_clock::now();
    const auto deadline = start + std::chrono::seconds(limit);
    for (;;) {
        const cudaError_t ce = cudaStreamQuery(s);
        if (ce == cudaSuccess) return cudaSuccess;
        if (ce != cudaErrorNotReady) return ce;
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            basalt::log::error("basalt", "window sync: stream wedged >%ld s -- exiting so the server restarts the engine", limit);
            basalt::core::end_engine(basalt::core::kStallExit);
        }
        if (now - start > std::chrono::milliseconds(2))
            std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
}
inline cudaError_t sync_event_deadline(cudaEvent_t e) {
    const long limit = sync_is_gfx103x() ? sync_timeout_s() : 0;
    if (limit <= 0) return cudaEventSynchronize(e);
    const auto start = std::chrono::steady_clock::now();
    const auto deadline = start + std::chrono::seconds(limit);
    for (;;) {
        const cudaError_t ce = cudaEventQuery(e);
        if (ce == cudaSuccess) return cudaSuccess;
        if (ce != cudaErrorNotReady) return ce;
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            basalt::log::error("basalt", "window sync: event wedged >%ld s -- exiting so the server restarts the engine", limit);
            basalt::core::end_engine(basalt::core::kStallExit);
        }
        if (now - start > std::chrono::milliseconds(2))
            std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
}

/// a stream synchronize, timed as gpu_wait
inline cudaError_t host_sync(cudaStream_t s) {
    window_clock::Timer t(window_clock::Part::gpu_wait);
    return sync_stream_deadline(s);
}

/// an event synchronize, timed as gpu_wait
inline cudaError_t host_sync(cudaEvent_t e) {
    window_clock::Timer t(window_clock::Part::gpu_wait);
    return sync_event_deadline(e);
}

/// a host loop spinning on mapped memory for the GPU: its whole span is gpu_wait
class HostSpin {
public:
    HostSpin() : t(window_clock::Part::gpu_wait) {}
    HostSpin(const HostSpin&) = delete;
    HostSpin& operator=(const HostSpin&) = delete;

private:
    window_clock::Timer t;
};

/// a graph replay, timed as launch
inline cudaError_t timed_graph_launch(cudaGraphExec_t g, cudaStream_t s) {
    window_clock::Timer t(window_clock::Part::launch);
    return cudaGraphLaunch(g, s);
}

}  // namespace basalt::core::window_sync
