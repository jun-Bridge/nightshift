// qpu-engine runtime implementation. The design is in the header comment of runtime.h.
#include "runtime.h"

#include <arm_neon.h>
#include <sys/mman.h>

#include <c10/core/Allocator.h>
#include <c10/util/Exception.h>
#include <torch/csrc/Exceptions.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace qpu {

namespace {

constexpr size_t kPage = 4096;
constexpr size_t kSmallMax = 1u << 20;   // power-of-two size classes up to this size
constexpr size_t kLargeStep = 256u << 10;
constexpr uint64_t kSecond = 1'000'000'000ull;
constexpr uint64_t kWithdrawWait = 4 * kSecond;  // finish within the manager's WITHDRAW_TIMEOUT (5 s)
constexpr uint64_t kSyncWait = 10 * kSecond;     // comfortably above the v3d kernel job timeout (reset)
constexpr auto kStormWindow = std::chrono::minutes(10);
constexpr size_t kStormCount = 3;
constexpr size_t kChunk = 512;                   // NEON batched read unit (fastest in measurements)
constexpr size_t kSplitMin = 512u << 10;         // split over two threads from this size up
constexpr size_t kArena = 2u << 20;              // CPU-written uniform and table area
constexpr size_t kAlign = 16;

PyObject *g_unavailable = nullptr;
PyObject *g_reset = nullptr;

// Copy 512 B as eight 64 B loads and stores. WC memory bypasses the cache, so larger requests are faster.
void copy_chunks(uint8_t *dst, const uint8_t *src, size_t n)
{
    for (; n >= kChunk; n -= kChunk, src += kChunk, dst += kChunk) {
        const uint8x16x4_t a = vld1q_u8_x4(src);
        const uint8x16x4_t b = vld1q_u8_x4(src + 64);
        const uint8x16x4_t c = vld1q_u8_x4(src + 128);
        const uint8x16x4_t d = vld1q_u8_x4(src + 192);
        const uint8x16x4_t e = vld1q_u8_x4(src + 256);
        const uint8x16x4_t f = vld1q_u8_x4(src + 320);
        const uint8x16x4_t g = vld1q_u8_x4(src + 384);
        const uint8x16x4_t h = vld1q_u8_x4(src + 448);
        vst1q_u8_x4(dst, a);
        vst1q_u8_x4(dst + 64, b);
        vst1q_u8_x4(dst + 128, c);
        vst1q_u8_x4(dst + 192, d);
        vst1q_u8_x4(dst + 256, e);
        vst1q_u8_x4(dst + 320, f);
        vst1q_u8_x4(dst + 384, g);
        vst1q_u8_x4(dst + 448, h);
    }
    if (n != 0)
        std::memcpy(dst, src, n);
}

std::string open_reason(int status)
{
    switch (status) {
    case QE_ERR_PERM: return "render_permission_denied";
    case QE_ERR_NO_NODE:
    case QE_ERR_NOT_V3D: return "no_v3d_render_node";
    case QE_ERR_UNSUPPORTED_GPU: return "unsupported_gpu";
    case QE_ERR_NO_CSD: return "kernel_too_old";
    default: return "driver_withdrawn";
    }
}

// Add the GEM handle of the live block containing address a to handles, once (under mu_; attach only used buffers).
void add_ref(const std::map<uint32_t, Block *> &by_addr, std::vector<uint32_t> &handles, uint32_t a)
{
    auto it = by_addr.upper_bound(a);
    if (it == by_addr.begin())
        return;
    --it;
    if (a - it->first < it->second->bo.size &&
        std::find(handles.begin(), handles.end(), it->second->bo.handle) == handles.end())
        handles.push_back(it->second->bo.handle);
}

}  // namespace

size_t round_size(size_t n)
{
    if (n <= kPage)
        return kPage;
    if (n <= kSmallMax) {
        size_t s = kPage;
        while (s < n)
            s <<= 1;
        return s;
    }
    return (n + kLargeStep - 1) / kLargeStep * kLargeStep;
}

void read_wc(void *dst, const void *src, size_t n)
{
    auto *d = static_cast<uint8_t *>(dst);
    const auto *s = static_cast<const uint8_t *>(src);
    if (n < kSplitMin) {
        copy_chunks(d, s, n);
        return;
    }
    // A new thread reads the first half (aligned to the chunk size), this thread reads the second half.
    const size_t half = n / 2 / kChunk * kChunk;
    std::thread t;
    try {
        t = std::thread(copy_chunks, d, s, half);
    } catch (const std::system_error &) {  // thread limit etc.: read everything on one thread
        copy_chunks(d, s, n);
        return;
    }
    copy_chunks(d + half, s + half, n - half);
    t.join();
}

namespace {

void read_runs_range(uint8_t *dst, const uint8_t *src, size_t run_bytes, const std::vector<int64_t> &sizes,
                     const std::vector<int64_t> &step, int64_t first, int64_t last)
{
    const size_t dims = sizes.size();
    std::vector<int64_t> idx(dims, 0);
    int64_t off = 0;
    for (int64_t r = first, k = static_cast<int64_t>(dims) - 1; k >= 0; --k) {  // unravel first into indices
        idx[k] = r % sizes[k];
        r /= sizes[k];
        off += idx[k] * step[k];
    }
    for (int64_t r = first; r < last; ++r, dst += run_bytes) {
        copy_chunks(dst, src + off, run_bytes);
        for (int64_t k = static_cast<int64_t>(dims) - 1; k >= 0; --k) {
            if (++idx[k] < sizes[k]) {
                off += step[k];
                break;
            }
            off -= (sizes[k] - 1) * step[k];
            idx[k] = 0;
        }
    }
}

}  // namespace

void read_wc_runs(void *dst, const void *src, size_t run_bytes, const std::vector<int64_t> &sizes,
                  const std::vector<int64_t> &step)
{
    auto *d = static_cast<uint8_t *>(dst);
    const auto *s = static_cast<const uint8_t *>(src);
    int64_t runs = 1;
    for (const int64_t n : sizes)
        runs *= n;
    if (runs == 0 || run_bytes == 0)
        return;
    if (runs < 2 || static_cast<size_t>(runs) * run_bytes < kSplitMin) {
        read_runs_range(d, s, run_bytes, sizes, step, 0, runs);
        return;
    }
    const int64_t half = runs / 2;
    std::thread t;
    try {
        t = std::thread(read_runs_range, d, s, run_bytes, std::cref(sizes), std::cref(step), 0, half);
    } catch (const std::system_error &) {
        read_runs_range(d, s, run_bytes, sizes, step, 0, runs);
        return;
    }
    read_runs_range(d + half * run_bytes, s, run_bytes, sizes, step, half, runs);
    t.join();
}

void qpu_delete(void *ctx)
{
    Runtime::get().release(static_cast<Block *>(ctx));
}

[[noreturn]] static void raise_py(PyObject *type, const std::string &msg)
{
    {
        pybind11::gil_scoped_acquire gil;
        PyErr_SetString(type != nullptr ? type : PyExc_RuntimeError, msg.c_str());
    }
    python_error e;
    e.persist();
    throw e;
}

void raise_unavailable(const std::string &reason, const std::string &detail)
{
    raise_py(g_unavailable, reason + ": " + detail);
}

void raise_reset(const std::string &detail)
{
    raise_py(g_reset, "gpu_reset: " + detail);
}

void set_error_types(PyObject *unavailable, PyObject *reset)
{
    Py_XINCREF(unavailable);
    Py_XINCREF(reset);
    g_unavailable = unavailable;
    g_reset = reset;
}

Runtime &Runtime::get()
{
    // Never freed, to avoid shutdown ordering problems (tensors freed after global destruction).
    static Runtime *rt = new Runtime();
    return *rt;
}

void Runtime::set_attach_hook(std::function<void()> hook)
{
    std::lock_guard<std::mutex> g(mu_);
    hook_ = std::move(hook);
}

void Runtime::open(const std::string &node, uint64_t share)
{
    if (state_.load() == State::Forked)
        throw std::runtime_error("forked_child: the device cannot be used in a forked child process");
    std::lock_guard<std::mutex> g(mu_);
    if (state_.load() == State::Attached)
        return;
    qe_dev *dev = nullptr;
    const int status = qe_open(node.c_str(), &dev);
    if (status != QE_OK)
        throw std::runtime_error(open_reason(status) + ": qe_open(" + node + "): " + qe_strerror(status));
    dev_ = dev;
    share_ = share;
    allocated_ = reserved_ = 0;
    checked_seq_ = qe_submit_seq(dev_);
    uint64_t n = 0;
    reset_base_ = qe_reset_count(dev_, &n) == QE_OK ? n : 0;
    reset_times_.clear();
    reason_.clear();
    detail_.clear();
    state_.store(State::Attached);
}

void Runtime::withdraw(const std::string &reason)
{
    if (state_.load() == State::Forked)
        return;
    std::lock_guard<std::mutex> g(mu_);
    withdraw_locked(reason);
}

void Runtime::withdraw_locked(const std::string &reason)
{
    if (state_.load() != State::Attached) {
        if (reason_.empty())
            reason_ = reason;
        return;
    }
    state_.store(State::Withdrawn);
    reason_ = reason;
    detail_.clear();
    // BOs can be dropped only after in-flight work finishes. Continue even on timeout: the kernel holds the GEM
    // objects until the jobs finish, so the GPU never uses freed memory even after the handles are closed.
    (void)qe_wait_idle(dev_, kWithdrawWait);
    // Remap live tensors to anonymous memory at the same address. Touching such a tensor makes check_storage raise
    // driver_withdrawn instead of SIGSEGV, and a racing access that slips past that check just reads zeros.
    for (Block *b : live_) {
        void *p = mmap(b->bo.cpu_ptr, b->bo.size, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
        if (p == MAP_FAILED)  // if remapping fails, keep the mapping (it stays valid after the fd is closed)
            b->bo.cpu_ptr = nullptr;
        qe_bo handle = b->bo;  // close_handle clears the struct. Mapping address and size stay for munmap on free
        (void)qe_bo_close_handle(dev_, &handle);
        b->bo.handle = b->bo.gpu_addr = 0;
    }
    live_.clear();
    by_addr_.clear();
    free_cache_locked();
    qe_close(dev_);
    dev_ = nullptr;
    allocated_ = reserved_ = share_ = 0;
    gen_.fetch_add(1);
}

void Runtime::before_fork()
{
    mu_.lock();
    stats_mu_.lock();
}

void Runtime::after_fork_parent()
{
    stats_mu_.unlock();
    mu_.unlock();
}

void Runtime::after_fork_child()
{
    stats_mu_.unlock();
    mu_.unlock();
    if (state_.load() != State::Attached)
        return;
    state_.store(State::Forked);
    // The child holds none of the parent's GPU resources. If it kept the inherited BO mappings and render node fd,
    // the GEM objects would stay alive while the child lives (DataLoader workers etc.), even after the parent frees
    // blocks or withdraws. The open file is shared with the parent, so no ioctls at all (closing GEM handles or
    // syncobjs would destroy the parent's).
    for (Block *b : live_) {  // tensors still point here, so remap the same address to anonymous memory. munmap on free
        void *p = mmap(b->bo.cpu_ptr, b->bo.size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                       -1, 0);
        if (p == MAP_FAILED)
            b->bo.cpu_ptr = nullptr;
    }
    live_.clear();
    for (auto &[size, b] : free_) {
        if (b->bo.cpu_ptr != nullptr)
            munmap(b->bo.cpu_ptr, b->bo.size);
        delete b;
    }
    free_.clear();
    qe_forget(dev_);
    dev_ = nullptr;
    allocated_ = reserved_ = share_ = 0;
}

void Runtime::set_reason(const std::string &reason, const std::string &detail)
{
    if (state_.load() == State::Forked)
        return;
    std::lock_guard<std::mutex> g(mu_);
    reason_ = reason;
    detail_ = detail;
}

std::string Runtime::reason()
{
    if (state_.load() == State::Forked)
        return "forked_child";
    std::lock_guard<std::mutex> g(mu_);
    return reason_;
}

void Runtime::raise_state(const char *what)
{
    const State st = state_.load();
    if (st == State::Forked)
        raise_unavailable("forked_child", std::string(what) + ": the device cannot be used in a forked child process");
    std::string r, detail;
    {
        std::lock_guard<std::mutex> g(mu_);
        r = reason_.empty() ? "driver_withdrawn" : reason_;
        detail = detail_;
    }
    raise_unavailable(r, std::string(what) + ": qpu device is unavailable" + (detail.empty() ? "" : ". " + detail));
}

void Runtime::ensure_usable(const char *what)
{
    State st = state_.load();
    if (st == State::Attached)
        return;
    if (st == State::Detached) {
        std::function<void()> hook;
        {
            std::lock_guard<std::mutex> g(mu_);
            hook = hook_;
        }
        if (hook)
            hook();  // Python attach procedure. On failure it records a reason instead of raising
        st = state_.load();
        if (st == State::Attached)
            return;
    }
    raise_state(what);
}

void Runtime::check_storage(const c10::DataPtr &dp)
{
    const auto *b = static_cast<const Block *>(dp.get_context());
    if (b == nullptr)  // tensor with zero elements
        return;
    if (state_.load() != State::Attached || b->generation != gen_.load())
        raise_state("qpu tensor created before withdrawal");
}

Block *Runtime::take_cached(size_t size)
{
    auto it = free_.lower_bound(size);
    if (it == free_.end())
        return nullptr;
    // Small classes accept only the exact class; large blocks accept up to 1.25x (cap on waste).
    const bool fits = size <= kSmallMax ? it->first == size : it->first <= size + size / 4;
    if (!fits)
        return nullptr;
    Block *b = it->second;
    free_.erase(it);
    return b;
}

void Runtime::free_cache_locked()
{
    for (auto &[size, b] : free_) {
        (void)qe_bo_free(dev_, &b->bo);
        reserved_ -= size;
        delete b;
    }
    free_.clear();
}

Block *Runtime::allocate(size_t nbytes, bool internal)
{
    ensure_usable("qpu memory allocation");
    const size_t size = round_size(nbytes);
    std::unique_lock<std::mutex> g(mu_);
    if (state_.load() != State::Attached) {
        g.unlock();
        raise_state("qpu memory allocation");
    }
    Block *b = take_cached(size);
    if (b == nullptr) {
        if (reserved_ + size > share_)
            free_cache_locked();
        const uint64_t share = share_, used = allocated_;
        int status = QE_ERR_NOMEM;
        qe_bo bo{};
        if (size <= UINT32_MAX && reserved_ + size <= share_) {
            status = qe_bo_alloc(dev_, static_cast<uint32_t>(size), &bo);
            if (status == QE_ERR_NOMEM && !free_.empty()) {
                free_cache_locked();
                status = qe_bo_alloc(dev_, static_cast<uint32_t>(size), &bo);
            }
        }
        if (status != QE_OK) {
            g.unlock();
            TORCH_CHECK_WITH(OutOfMemoryError, false, "qpu out of memory: requested ", nbytes, " B (share ", share,
                             " B, in use ", used, " B, ", qe_strerror(status), ")");
        }
        try {
            b = new Block{bo, gen_.load()};
        } catch (...) {  // if the metadata cannot be created, give back the BO just allocated
            (void)qe_bo_free(dev_, &bo);
            throw;
        }
        reserved_ += size;
    }
    live_.insert(b);
    by_addr_[b->bo.gpu_addr] = b;
    b->internal = internal;
    if (!internal)
        allocated_ += b->bo.size;
    return b;
}

void Runtime::release(Block *b) noexcept
{
    if (b == nullptr)
        return;
    // fork child: the fd (open file) is shared with the parent, so closing GEM handles would destroy the parent's
    // buffers. Unmap only.
    if (state_.load() == State::Forked) {
        if (b->bo.cpu_ptr != nullptr)
            munmap(b->bo.cpu_ptr, b->bo.size);
        delete b;
        return;
    }
    std::lock_guard<std::mutex> g(mu_);
    if (b->generation != gen_.load() || state_.load() != State::Attached) {
        // Block from before withdrawal: its GEM handle was closed at withdrawal; only an anonymous mapping is left.
        if (b->bo.cpu_ptr != nullptr)
            munmap(b->bo.cpu_ptr, b->bo.size);
        delete b;
        return;
    }
    live_.erase(b);
    by_addr_.erase(b->bo.gpu_addr);
    if (!b->internal)
        allocated_ -= b->bo.size;
    free_.emplace(b->bo.size, b);
}

void Runtime::empty_cache()
{
    if (state_.load() != State::Attached)
        return;
    {
        // With no op in progress, also free kernel code and the arena (the next op recreates them). Wait first,
        // since the GPU may still be using them.
        std::lock_guard<std::mutex> lg(launch_mu_);
        drop_launch_state_locked();
        if (active_ops_ == 0 && (arena_ != nullptr || !kernels_.empty() || !pending_.empty())) {
            synchronize();
            for (auto &[key, b] : kernels_)
                release(b);
            kernels_.clear();
            release(arena_);
            arena_ = nullptr;
            arena_off_ = 0;
            for (Block *b : pending_)
                release(b);
            pending_.clear();
        }
    }
    std::lock_guard<std::mutex> g(mu_);
    if (state_.load() == State::Attached)
        free_cache_locked();
}

MemInfo Runtime::mem_info()
{
    if (state_.load() == State::Forked)
        return {0, 0, 0};
    std::lock_guard<std::mutex> g(mu_);
    return {share_, allocated_, reserved_};
}

void Runtime::synchronize()
{
    // Attach if not attached yet (a process's first qpu op may be a CPU fallback). Raise if attaching fails.
    if (state_.load() != State::Attached)
        ensure_usable("qpu synchronize");
    std::unique_lock<std::mutex> g(mu_);
    if (state_.load() != State::Attached) {
        g.unlock();
        raise_state("qpu synchronize");
    }
    const uint64_t seq = qe_submit_seq(dev_);
    if (seq == checked_seq_)
        return;
    const int status = qe_wait_idle(dev_, kSyncWait);
    // Check the reset counter whatever the wait returned. Jobs ended by a reset still signal their syncobj.
    uint64_t n = 0;
    bool reset = status == QE_ERR_TIMEOUT;
    if (qe_reset_count(dev_, &n) == QE_OK && n != reset_base_) {
        resets_ += n - reset_base_;
        reset_base_ = n;
        reset = true;
    }
    checked_seq_ = seq;
    if (!reset) {
        if (status != QE_OK) {
            g.unlock();
            raise_reset(std::string("qe_wait_idle: ") + qe_strerror(status));
        }
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    reset_times_.push_back(now);
    while (!reset_times_.empty() && now - reset_times_.front() > kStormWindow)
        reset_times_.pop_front();
    if (reset_times_.size() >= kStormCount) {
        withdraw_locked("reset_storm");
        g.unlock();
        raise_unavailable("reset_storm", "3 GPU resets within 10 minutes. Restart the process");
    }
    g.unlock();
    raise_reset(status == QE_ERR_TIMEOUT ? "GPU work did not finish in time"
                                         : "GPU was reset. Results of work submitted before this sync were discarded");
}

bool Runtime::count_fallback(const std::string &op)
{
    std::lock_guard<std::mutex> g(stats_mu_);
    return ++fallback_[op] == 1;
}

std::map<std::string, uint64_t> Runtime::fallback_counts()
{
    std::lock_guard<std::mutex> g(stats_mu_);
    return fallback_;
}

uint64_t Runtime::resets()
{
    if (state_.load() == State::Forked)
        return 0;
    std::lock_guard<std::mutex> g(mu_);
    return resets_;
}

// ---- Kernel submission ----

void Runtime::drop_launch_state_locked()
{
    if (launch_gen_ == gen_.load())
        return;
    // After withdrawal the old blocks' GEM handles are already closed. release just unmaps and deletes them.
    for (auto &[key, b] : kernels_)
        release(b);
    kernels_.clear();
    if (arena_ != nullptr)
        release(arena_);
    arena_ = nullptr;
    arena_off_ = 0;
    for (Block *b : pending_)
        release(b);
    pending_.clear();
    active_ops_ = 0;
    launch_gen_ = gen_.load();
}

void Runtime::begin_op()
{
    ensure_usable("qpu kernel launch");
    std::lock_guard<std::mutex> lg(launch_mu_);
    drop_launch_state_locked();
    if (active_ops_ == 0) {
        bool idle = false;
        {
            std::lock_guard<std::mutex> g(mu_);
            idle = dev_ != nullptr && qe_done_seq(dev_) == qe_submit_seq(dev_);
        }
        if (idle) {
            arena_off_ = 0;
            for (Block *b : pending_)
                release(b);
            pending_.clear();
        }
    }
    active_ops_++;
}

void Runtime::end_op() noexcept
{
    std::lock_guard<std::mutex> lg(launch_mu_);
    if (active_ops_ > 0)
        active_ops_--;
}

uint32_t Runtime::host_data(const void *data, size_t n)
{
    std::lock_guard<std::mutex> lg(launch_mu_);
    drop_launch_state_locked();
    return host_data_locked(data, n);
}

uint32_t Runtime::host_data_locked(const void *data, size_t n)
{
    if (arena_ == nullptr) {
        // A block from the cache may still be in use by unfinished GPU work. Wait before the CPU writes to it.
        synchronize();
        arena_ = allocate(kArena, true);
        arena_off_ = 0;
    }
    const size_t need = (n + kAlign - 1) / kAlign * kAlign;
    if (arena_off_ + need <= arena_->bo.size) {
        const uint32_t addr = arena_->bo.gpu_addr + static_cast<uint32_t>(arena_off_);
        std::memcpy(static_cast<uint8_t *>(arena_->bo.cpu_ptr) + arena_off_, data, n);
        arena_off_ += need;
        return addr;
    }
    synchronize();
    Block *b = allocate(std::max<size_t>(n, 1), true);
    pending_.push_back(b);
    std::memcpy(b->bo.cpu_ptr, data, n);
    return b->bo.gpu_addr;
}

void Runtime::launch(const std::string &name, const std::string &key, const std::string &binary,
                     const std::vector<LaunchJob> &jobs)
{
    std::lock_guard<std::mutex> lg(launch_mu_);
    drop_launch_state_locked();
    Block *code = nullptr;
    if (auto it = kernels_.find(key); it != kernels_.end()) {
        code = it->second;
    } else {
        if (binary.empty())
            throw std::runtime_error("kernel binary is empty: " + name);
        synchronize();
        code = allocate(binary.size(), true);
        std::memcpy(code->bo.cpu_ptr, binary.data(), binary.size());
        kernels_.emplace(key, code);
    }
    std::vector<uint32_t> unif_addr(jobs.size());
    for (size_t i = 0; i < jobs.size(); i++) {
        const auto &u = jobs[i].uniforms;
        static const uint32_t zero = 0;
        unif_addr[i] = u.empty() ? host_data_locked(&zero, 4) : host_data_locked(u.data(), u.size() * 4);
    }
    std::unique_lock<std::mutex> g(mu_);
    if (state_.load() != State::Attached) {
        g.unlock();
        raise_state("qpu kernel launch");
    }
    std::vector<uint32_t> handles;
    for (size_t i = 0; i < jobs.size(); i++) {
        const LaunchJob &j = jobs[i];
        handles.clear();
        auto add = [&](uint32_t a) { add_ref(by_addr_, handles, a); };
        handles.push_back(code->bo.handle);
        add(unif_addr[i]);
        for (uint32_t v : j.uniforms)
            add(v);
        for (uint32_t v : j.refs)
            add(v);
        qe_csd_job job{};
        for (int d = 0; d < 3; d++)
            job.wg_count[d] = j.wg_count[d];
        job.wg_size = j.wg_size;
        job.wgs_per_sg = j.wgs_per_sg;
        job.shader_addr = code->bo.gpu_addr;
        job.uniforms_addr = unif_addr[i];
        job.flags = j.flags;
        job.bo_handles = handles.data();
        job.bo_count = static_cast<uint32_t>(handles.size());
        const int status = qe_submit_csd(dev_, &job);
        if (status != QE_OK) {
            g.unlock();
            throw std::runtime_error("qe_submit_csd(" + name + "): " + qe_strerror(status));
        }
    }
    g.unlock();
}

uint32_t Runtime::gpu_addr(const c10::DataPtr &dp, const void *ptr)
{
    auto *b = static_cast<Block *>(dp.get_context());
    if (b == nullptr)
        return 0;
    check_storage(dp);
    return b->bo.gpu_addr +
           static_cast<uint32_t>(static_cast<const uint8_t *>(ptr) - static_cast<const uint8_t *>(b->bo.cpu_ptr));
}

// ---- Recorded graphs ----

Runtime::GraphRec &Runtime::graph_locked(uint64_t id)
{
    auto it = graphs_.find(id);
    if (it == graphs_.end())
        throw std::invalid_argument("no such graph recording");
    return it->second;
}

uint64_t Runtime::graph_new(size_t arena_bytes, size_t const_bytes, uint32_t *arena_addr, uint32_t *const_addr)
{
    std::lock_guard<std::mutex> lg(launch_mu_);
    GraphRec rec;
    rec.generation = gen_.load();
    try {
        rec.arena = allocate(std::max<size_t>(arena_bytes, 4), true);
        rec.blocks.push_back(rec.arena);
        rec.consts = allocate(std::max<size_t>(const_bytes, 4), true);
        rec.blocks.push_back(rec.consts);
    } catch (...) {
        for (Block *b : rec.blocks)
            release(b);
        throw;
    }
    *arena_addr = rec.arena->bo.gpu_addr;
    *const_addr = rec.consts->bo.gpu_addr;
    const uint64_t id = next_graph_++;
    graphs_.emplace(id, std::move(rec));
    return id;
}

void Runtime::graph_write(uint64_t id, size_t offset, const std::string &data)
{
    std::lock_guard<std::mutex> lg(launch_mu_);
    GraphRec &r = graph_locked(id);
    if (r.generation != gen_.load() || state_.load() != State::Attached)
        raise_state("qpu graph recording");
    if (offset > r.consts->bo.size || data.size() > r.consts->bo.size - offset)
        throw std::out_of_range("write outside the graph constant area");
    std::memcpy(static_cast<uint8_t *>(r.consts->bo.cpu_ptr) + offset, data.data(), data.size());
}

void Runtime::graph_jobs(uint64_t id, int which, const std::vector<GraphStep> &steps)
{
    if (which != 0 && which != 1)
        throw std::invalid_argument("job list must be 0 (setup) or 1 (run)");
    std::lock_guard<std::mutex> lg(launch_mu_);
    GraphRec &r = graph_locked(id);
    if (r.lists[which] != nullptr)
        throw std::logic_error("job list already recorded");
    size_t words = 0;
    for (const auto &st : steps) {
        if (r.code.find(st.key) == r.code.end()) {
            if (st.binary.empty())
                throw std::runtime_error("kernel binary is empty: " + st.name);
            Block *c = allocate(st.binary.size(), true);
            r.blocks.push_back(c);
            std::memcpy(c->bo.cpu_ptr, st.binary.data(), st.binary.size());
            r.code.emplace(st.key, c);
        }
        for (const auto &j : st.jobs)
            words += std::max<size_t>(1, j.uniforms.size());
    }
    Block *unif = allocate(std::max<size_t>(words, 1) * 4, true);
    r.blocks.push_back(unif);
    qe_joblist *raw = nullptr;
    int status = qe_joblist_create(&raw);
    if (status != QE_OK)
        throw std::runtime_error(std::string("qe_joblist_create: ") + qe_strerror(status));
    std::unique_ptr<qe_joblist, void (*)(qe_joblist *)> list(raw, qe_joblist_destroy);
    std::unique_lock<std::mutex> g(mu_);
    if (r.generation != gen_.load() || state_.load() != State::Attached) {
        g.unlock();
        raise_state("qpu graph recording");
    }
    auto *u = static_cast<uint32_t *>(unif->bo.cpu_ptr);
    size_t at = 0;
    std::vector<uint32_t> handles;
    for (const auto &st : steps) {
        Block *code = r.code.at(st.key);
        for (const auto &j : st.jobs) {
            const uint32_t uaddr = unif->bo.gpu_addr + static_cast<uint32_t>(at * 4);
            if (j.uniforms.empty()) {
                u[at++] = 0;
            } else {
                std::memcpy(u + at, j.uniforms.data(), j.uniforms.size() * 4);
                at += j.uniforms.size();
            }
            handles.clear();
            handles.push_back(code->bo.handle);
            add_ref(by_addr_, handles, uaddr);
            for (uint32_t v : j.uniforms)
                add_ref(by_addr_, handles, v);
            for (uint32_t v : j.refs)
                add_ref(by_addr_, handles, v);
            qe_csd_job job{};
            for (int d = 0; d < 3; d++)
                job.wg_count[d] = j.wg_count[d];
            job.wg_size = j.wg_size;
            job.wgs_per_sg = j.wgs_per_sg;
            job.shader_addr = code->bo.gpu_addr;
            job.uniforms_addr = uaddr;
            job.flags = j.flags;
            job.bo_handles = handles.data();
            job.bo_count = static_cast<uint32_t>(handles.size());
            status = qe_joblist_add(list.get(), &job);  // copies the settings and handles
            if (status != QE_OK) {
                g.unlock();
                throw std::runtime_error(std::string("qe_joblist_add: ") + qe_strerror(status));
            }
        }
    }
    g.unlock();
    r.lists[which] = list.release();
}

void Runtime::graph_submit(uint64_t id, int which)
{
    if (which != 0 && which != 1)
        throw std::invalid_argument("job list must be 0 (setup) or 1 (run)");
    if (state_.load() != State::Attached)
        ensure_usable("qpu graph run");
    std::lock_guard<std::mutex> lg(launch_mu_);
    GraphRec &r = graph_locked(id);
    if (r.lists[which] == nullptr)
        throw std::logic_error("job list not recorded");
    std::unique_lock<std::mutex> g(mu_);
    if (r.generation != gen_.load() || state_.load() != State::Attached) {
        g.unlock();
        raise_state("qpu graph run");
    }
    uint32_t done = 0;
    const int status = qe_joblist_submit(dev_, r.lists[which], 0, qe_joblist_count(r.lists[which]), &done);
    g.unlock();
    if (status != QE_OK)
        throw std::runtime_error("qe_joblist_submit(" + std::to_string(done) + " submitted): " + qe_strerror(status));
}

void Runtime::graph_free(uint64_t id) noexcept
{
    GraphRec rec;
    {
        std::lock_guard<std::mutex> lg(launch_mu_);
        auto it = graphs_.find(id);
        if (it == graphs_.end())
            return;
        rec = std::move(it->second);
        graphs_.erase(it);
    }
    {
        // Do not return blocks to the cache before this recording's jobs finish. The next sync point checks for resets.
        std::lock_guard<std::mutex> g(mu_);
        if (state_.load() == State::Attached && rec.generation == gen_.load())
            (void)qe_wait_idle(dev_, kSyncWait);
    }
    for (qe_joblist *l : rec.lists)
        if (l != nullptr)
            qe_joblist_destroy(l);
    for (Block *b : rec.blocks)
        release(b);
}

}  // namespace qpu

