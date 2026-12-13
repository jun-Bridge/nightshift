// qpu-engine runtime: device state, BO allocation cache, synchronization, withdrawal, statistics.
//
// Locking rules (deadlock avoidance):
//  - Every state change happens under mu_.
//  - Never take the Python GIL while holding mu_. Python exceptions are therefore raised after mu_ is released.
//  - mu_ and stats_mu_ are taken before fork and released after. A thread holding mu_ never waits for the GIL, so
//    the forking thread (which holds the GIL) can wait for the locks without deadlock. Once the child is Forked,
//    the device path refuses without taking locks.
#pragma once

#include <Python.h>
#include <c10/core/Allocator.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <unordered_map>
#include <string>
#include <unordered_set>
#include <vector>

#include "qpu.h"

namespace qpu {

enum class State : int { Detached = 0, Attached = 1, Withdrawn = 2, Forked = 3 };

// One GPU buffer. The DataPtr context of a tensor storage points to it.
struct Block {
    qe_bo bo{};
    uint64_t generation = 0;  // generation of the attach that created it. Dead once withdrawal bumps the generation
    bool internal = false;    // runtime-internal (kernel code, uniform arena). Not counted in allocated
};

struct MemInfo {
    uint64_t share;      // share granted by the manager service
    uint64_t allocated;  // sum of blocks used by tensors (rounded up to size class)
    uint64_t reserved;   // allocated + cached blocks + runtime-internal blocks (kernel code, arena)
};

// Size classes: up to 4 KiB -> 4 KiB, up to 1 MiB -> power of two, above that -> multiple of 256 KiB.
size_t round_size(size_t n);

// Read from a WC mapping (BO). NEON 512 B batched reads; 512 KiB and up is split over two threads (3.3x memcpy).
void read_wc(void *dst, const void *src, size_t n);
// Read many contiguous runs of equal length and pack them into dst. Run r starts at src + Σ idx_k·step[k] (bytes),
// where idx is r unravelled over sizes (outer dims). When the total is large, two threads each read half the runs.
void read_wc_runs(void *dst, const void *src, size_t run_bytes, const std::vector<int64_t> &sizes,
                  const std::vector<int64_t> &step);

void qpu_delete(void *ctx);

// One GPU job, same as a Dispatch in the kernel plan (kernels/*.py). refs are buffer addresses the kernel reads or
// writes that are not in the uniforms (A, B, C in a tile table, etc.); used only to pick the BOs to attach to the job.
struct LaunchJob {
    uint32_t wg_count[3];
    uint32_t wg_size;
    uint32_t wgs_per_sg;
    uint32_t flags;
    std::vector<uint32_t> uniforms;
    std::vector<uint32_t> refs;
};

class Runtime {
public:
    static Runtime &get();

    // Hook that runs the Python attach procedure (control socket hello/welcome -> open). The hook takes the GIL.
    void set_attach_hook(std::function<void()> hook);
    // Open the render node and set the share. On failure, std::runtime_error("<reason code>: description").
    void open(const std::string &node, uint64_t share);
    // Withdraw: block new work, wait for in-flight work, remap used BOs to anonymous memory, close the fd.
    void withdraw(const std::string &reason);
    // Record why attaching failed (called by the Python attach procedure).
    void set_reason(const std::string &reason, const std::string &detail);
    // fork handling (pthread_atfork). Take both locks just before so the child never inherits a held lock; release after.
    // Only children of a process that was using the device (attached) are blocked. Children of a process that has
    // not attached yet or has withdrawn may attach on their own (same rule as cuda).
    void before_fork();
    void after_fork_parent();
    void after_fork_child();

    State state() const { return state_.load(); }
    std::string reason();
    uint64_t generation() const { return gen_.load(); }

    // Check the device is usable. If not attached yet, call the hook to attach. Raises a Python exception if unusable.
    void ensure_usable(const char *what);
    // Check this storage was created by the current attach (tensors created before a withdrawal are unusable).
    void check_storage(const c10::DataPtr &dp);

    Block *allocate(size_t nbytes, bool internal = false);
    void release(Block *b) noexcept;
    void empty_cache();
    MemInfo mem_info();

    // Wait for all submitted GPU work and check for resets. Call before the CPU reads or writes a BO.
    // If nothing was submitted since the last check, this takes the lock once and returns.
    void synchronize();

    // ---- Kernel submission ----
    // Brackets one op. begin_op rewinds the arena (CPU-written uniforms and tables) to the start when no op is in
    // progress and all submitted work is known to be done. Rewinds happen only between ops, so an address an op
    // received stays valid until that op finishes submitting.
    void begin_op();
    void end_op() noexcept;
    // Write small CPU data into the arena and return its GPU address (16-byte aligned). On overflow, allocate a
    // separate block (after a sync).
    uint32_t host_data(const void *data, size_t n);
    // Upload the kernel for key (source key) on first use, then submit the jobs with no waits in between. Each job
    // attaches only the BOs holding the kernel and uniforms plus live blocks that uniform values or refs point to.
    void launch(const std::string &name, const std::string &key, const std::string &binary,
                const std::vector<LaunchJob> &jobs);
    // GPU address of ptr inside the storage. 0 if the storage is empty.
    uint32_t gpu_addr(const c10::DataPtr &dp, const void *ptr);

    // ---- Recorded graphs ----
    // One subgraph from the compile path. Owns its arena, constant area, uniforms and kernel code blocks (so the code
    // it points to survives empty_cache dropping the shared kernel cache). Two job lists (0 setup, 1 run) are
    // recorded once and replayed as is.
    struct GraphStep {
        std::string name, key, binary;
        std::vector<LaunchJob> jobs;
    };
    // New recording. Returns the GPU addresses of the arena and constant area.
    uint64_t graph_new(size_t arena_bytes, size_t const_bytes, uint32_t *arena_addr, uint32_t *const_addr);
    // Write at offset in the constant area (once, at record time).
    void graph_write(uint64_t id, size_t offset, const std::string &data);
    // Record job list which (0 setup, 1 run). Each job attaches only the blocks it uses, same rule as launch.
    void graph_jobs(uint64_t id, int which, const std::vector<GraphStep> &steps);
    // Submit a recorded job list with no waits in between (does not wait; waiting happens at sync points).
    void graph_submit(uint64_t id, int which);
    void graph_free(uint64_t id) noexcept;

    // CPU fallback statistics. Returns true for an op seen for the first time.
    bool count_fallback(const std::string &op);
    std::map<std::string, uint64_t> fallback_counts();
    uint64_t resets();

private:
    Runtime() = default;
    Block *take_cached(size_t size);
    void drop_launch_state_locked();  // under launch_mu_. Frees kernel and arena blocks from another generation
    uint32_t host_data_locked(const void *data, size_t n);
    void free_cache_locked();
    void withdraw_locked(const std::string &reason);
    [[noreturn]] void raise_state(const char *what);

    std::mutex mu_;
    std::atomic<State> state_{State::Detached};
    std::atomic<uint64_t> gen_{1};
    std::function<void()> hook_;
    std::string reason_;
    std::string detail_;  // description of the reason (with guidance). Included in exception messages
    qe_dev *dev_ = nullptr;

    uint64_t share_ = 0, allocated_ = 0, reserved_ = 0;
    std::multimap<size_t, Block *> free_;
    std::unordered_set<Block *> live_;

    uint64_t checked_seq_ = 0;  // completion and resets have been checked up to this submit number
    uint64_t reset_base_ = 0;
    uint64_t resets_ = 0;
    std::deque<std::chrono::steady_clock::time_point> reset_times_;

    std::map<uint32_t, Block *> by_addr_;  // live blocks keyed by GPU address (under mu_)

    // Kernel submission state. Lock order is launch_mu_ -> mu_ (allocate and synchronize take mu_).
    std::mutex launch_mu_;
    uint64_t launch_gen_ = 0;
    int active_ops_ = 0;
    std::unordered_map<std::string, Block *> kernels_;
    Block *arena_ = nullptr;
    size_t arena_off_ = 0;
    std::vector<Block *> pending_;  // CPU-written blocks outside the arena. Freed at the next rewind

    struct GraphRec {
        uint64_t generation = 0;
        std::vector<Block *> blocks;                      // every block this recording owns (for freeing)
        Block *arena = nullptr, *consts = nullptr;
        std::unordered_map<std::string, Block *> code;    // source key -> code block
        qe_joblist *lists[2] = {nullptr, nullptr};
    };
    std::unordered_map<uint64_t, GraphRec> graphs_;       // under launch_mu_
    uint64_t next_graph_ = 1;
    GraphRec &graph_locked(uint64_t id);

    std::mutex stats_mu_;
    std::map<std::string, uint64_t> fallback_;
};

// Python exceptions (qpu_engine.QPUUnavailableError, QPUResetError). The module registers the types.
[[noreturn]] void raise_unavailable(const std::string &reason, const std::string &detail);
[[noreturn]] void raise_reset(const std::string &detail);
// Register the Python types for the two exceptions above (holds one reference each, never released).
void set_error_types(PyObject *unavailable, PyObject *reset);

// Register the PrivateUse1 hooks (once, at module init).
void register_hooks();

// Whether CPU fallback is allowed (false if QPU_FALLBACK=0).
extern std::atomic<bool> g_fallback_enabled;

}  // namespace qpu
