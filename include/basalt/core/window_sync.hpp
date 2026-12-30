// include/basalt/core/window_sync.hpp - the blocking CUDA waits of the decode path with their window clocks on:
// a model's own syncs and graph replays go through these so their time lands in the same parts the shared driver
// code times (window_clock.hpp).  Replay/host-side calls only: none of these may run inside a graph capture, the
// rule every Timer already carries.  Never wrap a call that is already timed: the two Timers would count the same
// span twice (examples that carry their own clocks: CapturedGraph::launch / wait_ms, PeerExperts::read_wait /
// read_until, the pool's finish/run, and the batch driver's syncs).
#pragma once

#include "basalt/gpu/runtime.hpp"

#include "basalt/core/window_clock.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace basalt::core::window_sync {

/// Deadline for the blocking waits below: a copy wedged on this card's copy engine never signals, and an
/// unbounded synchronize turns it into a multi-minute stall killed by the server's silence watchdog. Poll
/// with a deadline instead; on expiry lay down the way that watchdog does (exit 70) so the server restarts
/// the engine and re-reads the prompt promptly. BASALT_SYNC_TIMEOUT_S overrides (0 = unbounded). Decode
/// window syncs complete in well under a second when healthy, so the budget never fires spuriously there;
/// long prefill passes do not synchronize through here.
inline long sync_timeout_s() {
    static const long v = []() {
        const char* e = std::getenv("BASALT_SYNC_TIMEOUT_S");
        return e ? std::atol(e) : 120;
    }();
    return v;
}
inline cudaError_t sync_stream_deadline(cudaStream_t s) {
    const long limit = sync_timeout_s();
    if (limit <= 0) return cudaStreamSynchronize(s);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(limit);
    for (;;) {
        const cudaError_t ce = cudaStreamQuery(s);
        if (ce == cudaSuccess) return cudaSuccess;
        if (ce != cudaErrorNotReady) return ce;
        if (std::chrono::steady_clock::now() >= deadline) {
            std::fprintf(stderr, "[basalt] window sync: stream wedged >%ld s -- exiting so the server restarts the engine\n", limit);
            std::fflush(stderr);
            std::_Exit(70);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}
inline cudaError_t sync_event_deadline(cudaEvent_t e) {
    const long limit = sync_timeout_s();
    if (limit <= 0) return cudaEventSynchronize(e);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(limit);
    for (;;) {
        const cudaError_t ce = cudaEventQuery(e);
        if (ce == cudaSuccess) return cudaSuccess;
        if (ce != cudaErrorNotReady) return ce;
        if (std::chrono::steady_clock::now() >= deadline) {
            std::fprintf(stderr, "[basalt] window sync: event wedged >%ld s -- exiting so the server restarts the engine\n", limit);
            std::fflush(stderr);
            std::_Exit(70);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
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
