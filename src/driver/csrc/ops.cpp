// qpu device registration (PrivateUse1): allocator, device guard, hooks, basic ops, CPU fallback.
//
// Copy paths (measured): BOs are mapped write-combined (WC) on the CPU.
//  - CPU -> qpu: memcpy writes (2.4 GB/s, same as normal memory).
//  - qpu -> CPU: read_wc (NEON 512 B batches + two threads, 2.1 GB/s). Per-element reads drop below 0.6 GB/s, so
//    even a non-contiguous tensor first reads its whole covered byte range, then is reshaped in CPU memory.
//  - Always synchronize before the CPU reads or writes a BO (one lock if nothing new was submitted). This also
//    prevents the race where the CPU writes a tensor that reused a freed block from the cache while the GPU
//    still reads that block for older work.
#include <ATen/EmptyTensor.h>
#include <ATen/MemoryOverlap.h>
#include <c10/util/safe_numerics.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <ATen/native/CPUFallback.h>
#include <ATen/native/Resize.h>
#include <ATen/ops/_reshape_alias_native.h>
#include <ATen/ops/as_strided_native.h>
#include <ATen/ops/set_native.h>
#include <ATen/ops/unfold_native.h>
#include <ATen/ops/view_as_complex_native.h>
#include <ATen/ops/view_as_real_native.h>
#include <ATen/ops/view_native.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <torch/library.h>

#include <ATen/CPUGeneratorImpl.h>
#include <ATen/Functions.h>

#include <atomic>
#include <optional>
#include <cstdlib>
#include <cstring>

#include "runtime.h"

namespace qpu {

std::atomic<bool> g_fallback_enabled{[] {
    const char *v = std::getenv("QPU_FALLBACK");
    return v == nullptr || std::strcmp(v, "0") != 0;
}()};

namespace {

const c10::Device kDevice(c10::DeviceType::PrivateUse1, 0);

// ---- Allocator ----

struct QpuAllocator final : c10::Allocator {
    c10::DataPtr allocate(size_t nbytes) override
    {
        if (nbytes == 0)
            return {nullptr, nullptr, &qpu_delete, kDevice};
        Block *b = Runtime::get().allocate(nbytes);
        return {b->bo.cpu_ptr, b, &qpu_delete, kDevice};
    }
    // Raw allocation is unsupported because the context (Block) differs from the data address.
    c10::DeleterFnPtr raw_deleter() const override { return nullptr; }
    // Used by storage clone. Both sides are BOs.
    void copy_data(void *dest, const void *src, std::size_t count) const override
    {
        Runtime::get().synchronize();
        read_wc(dest, src, count);
    }
};

QpuAllocator g_allocator;
REGISTER_ALLOCATOR(c10::DeviceType::PrivateUse1, &g_allocator)

// ---- Device guard: one device (qpu:0), one default stream ----

struct QpuGuard final : c10::impl::DeviceGuardImplInterface {
    c10::DeviceType type() const override { return c10::DeviceType::PrivateUse1; }
    c10::Device exchangeDevice(c10::Device d) const override
    {
        check(d);
        return kDevice;
    }
    c10::Device getDevice() const override { return kDevice; }
    void setDevice(c10::Device d) const override { check(d); }
    void uncheckedSetDevice(c10::Device) const noexcept override {}
    c10::Stream getStream(c10::Device) const noexcept override
    {
        return c10::Stream(c10::Stream::DEFAULT, kDevice);
    }
    c10::Stream exchangeStream(c10::Stream) const noexcept override
    {
        return c10::Stream(c10::Stream::DEFAULT, kDevice);
    }
    c10::DeviceIndex deviceCount() const noexcept override { return 1; }
    static void check(c10::Device d)
    {
        TORCH_CHECK(!d.has_index() || d.index() == 0, "qpu has only one device, qpu:0: ", d);
    }
};

C10_REGISTER_GUARD_IMPL(PrivateUse1, QpuGuard);

// ---- Tensor storage helpers ----

// Byte range a tensor covers (from its storage offset). 0 if it has no elements. PyTorch strides are non-negative.
size_t span_bytes(const at::Tensor &t)
{
    if (t.numel() == 0)
        return 0;
    int64_t last = 0;
    for (int64_t i = 0; i < t.dim(); ++i)
        last += (t.size(i) - 1) * t.stride(i);
    return static_cast<size_t>(last + 1) * t.element_size();
}

// CPU tensor over the same memory as a qpu tensor (for writes). Not used for reads, since per-element reads are slow.
at::Tensor cpu_alias(const at::Tensor &t)
{
    return at::from_blob(t.data_ptr(), t.sizes(), t.strides(), at::TensorOptions().dtype(t.dtype()));
}

// Read a qpu tensor to the CPU. Per-element reads of WC memory are slow, so always read in large contiguous runs.
//  - Contiguous: read in one go.
//  - Inner contiguous run >= kMinRun and covered range more than twice the needed bytes (e.g. a column slice):
//    read each run and pack into a dense CPU tensor. Reading the whole covered range would read bytes we discard.
//  - Otherwise (transposes, small-stride skips, etc.): read the covered range at once into a CPU tensor
//    with the same strides.
constexpr size_t kMinRun = 256;

// Plan for reading straight into a dense (contiguous) layout. k is the number of dims outside the run
// (0 means the whole tensor is one run).
struct Packed {
    int64_t k;
    size_t run_bytes;
};

std::optional<Packed> packed_plan(const at::Tensor &src)
{
    int64_t k = src.dim(), run = 1;  // merge dims that are contiguous from the innermost out into one run
    while (k > 0 && (src.size(k - 1) == 1 || src.stride(k - 1) == run))
        run *= src.size(--k);
    const size_t run_bytes = static_cast<size_t>(run) * src.element_size();
    if (k == 0)
        return Packed{0, run_bytes};
    const size_t need = static_cast<size_t>(src.numel()) * src.element_size();
    if (run_bytes >= kMinRun && span_bytes(src) >= 2 * need)
        return Packed{k, run_bytes};
    return std::nullopt;
}

void read_packed(const at::Tensor &src, const Packed &p, void *dst)
{
    if (src.numel() == 0)
        return;
    if (p.k == 0) {
        read_wc(dst, src.data_ptr(), p.run_bytes);
        return;
    }
    std::vector<int64_t> sizes(src.sizes().begin(), src.sizes().begin() + p.k), step(p.k);
    for (int64_t i = 0; i < p.k; ++i)
        step[i] = src.stride(i) * src.element_size();
    read_wc_runs(dst, src.data_ptr(), p.run_bytes, sizes, step);
}

at::Tensor read_to_cpu(const at::Tensor &src)
{
    const auto opts = at::TensorOptions().dtype(src.dtype());
    if (const auto p = packed_plan(src)) {
        at::Tensor out = at::empty(src.sizes(), opts);
        read_packed(src, *p, out.data_ptr());
        return out;
    }
    const size_t span = span_bytes(src);
    at::Tensor buf = at::empty({static_cast<int64_t>(span)}, at::TensorOptions().dtype(at::kByte));
    read_wc(buf.data_ptr(), src.data_ptr(), span);
    return at::from_blob(buf.data_ptr(), src.sizes(), src.strides(), [buf](void *) {}, opts);
}

// Tensor without conj/neg bits. Only then can bytes be moved as is (conjugate and sign are only marked by bits).
bool plain(const at::Tensor &t)
{
    return !t.is_conj() && !t.is_neg();
}

// CPU tensor holding the logical values of src (qpu or cpu). Bits are resolved on the CPU.
at::Tensor logical_cpu(const at::Tensor &src)
{
    if (!src.is_privateuseone())
        return src.resolve_conj().resolve_neg();
    at::Tensor t = read_to_cpu(src);
    t._set_conj(src.is_conj());
    t._set_neg(src.is_neg());
    return t.resolve_conj().resolve_neg();
}

// CPU alias for writing over a qpu tensor. Carries dst's bits so CPU copy_/fill_ write the correct physical values.
at::Tensor write_alias(const at::Tensor &dst)
{
    at::Tensor a = cpu_alias(dst);
    a._set_conj(dst.is_conj());
    a._set_neg(dst.is_neg());
    return a;
}

// Whether the byte ranges covered by two tensors do not overlap.
bool disjoint(const at::Tensor &a, const at::Tensor &b)
{
    const auto *pa = static_cast<const uint8_t *>(a.data_ptr());
    const auto *pb = static_cast<const uint8_t *>(b.data_ptr());
    return pa + span_bytes(a) <= pb || pb + span_bytes(b) <= pa;
}

void check_qpu(const at::Tensor &t)
{
    Runtime::get().check_storage(t.storage().data_ptr());
}

// ---- Ops ----

at::Tensor empty_memory_format(c10::IntArrayRef size, std::optional<at::ScalarType> dtype,
                               std::optional<at::Layout> layout, std::optional<at::Device> device,
                               std::optional<bool> pin_memory, std::optional<at::MemoryFormat> memory_format)
{
    TORCH_CHECK(!pin_memory.value_or(false), "qpu tensors do not use pinned memory (pin_memory)");
    TORCH_CHECK(layout.value_or(at::kStrided) == at::kStrided, "qpu supports only the strided layout");
    if (device.has_value())
        QpuGuard::check(*device);
    const c10::DispatchKeySet ks(c10::DispatchKey::PrivateUse1);
    return at::detail::empty_generic(size, &g_allocator, ks, c10::dtype_or_default(dtype), memory_format);
}

at::Tensor empty_strided(c10::IntArrayRef size, c10::IntArrayRef stride, std::optional<at::ScalarType> dtype,
                         std::optional<at::Layout> layout, std::optional<at::Device> device,
                         std::optional<bool> pin_memory)
{
    TORCH_CHECK(!pin_memory.value_or(false), "qpu tensors do not use pinned memory (pin_memory)");
    TORCH_CHECK(layout.value_or(at::kStrided) == at::kStrided, "qpu supports only the strided layout");
    if (device.has_value())
        QpuGuard::check(*device);
    const c10::DispatchKeySet ks(c10::DispatchKey::PrivateUse1);
    return at::detail::empty_strided_generic(size, stride, &g_allocator, ks, c10::dtype_or_default(dtype));
}

at::Tensor copy_from(const at::Tensor &self, const at::Tensor &dst, bool /*non_blocking*/)
{
    const bool src_qpu = self.is_privateuseone(), dst_qpu = dst.is_privateuseone();
    TORCH_CHECK(src_qpu || self.is_cpu(), "qpu copies only to and from cpu: ", self.device());
    TORCH_CHECK(dst_qpu || dst.is_cpu(), "qpu copies only to and from cpu: ", dst.device());
    Runtime &rt = Runtime::get();
    rt.synchronize();
    if (src_qpu)
        check_qpu(self);
    if (dst_qpu) {
        check_qpu(dst);
        // Same rejections as CPU copy_: dst that writes one element more than once, dst that partly overlaps
        // the source (exact overlap is allowed).
        at::assert_no_internal_overlap(dst);
        if (src_qpu)
            at::assert_no_partial_overlap(dst, self);
    }
    if (self.numel() == 0)
        return dst;

    if (!dst_qpu) {  // qpu -> cpu
        // If dst is contiguous and the source can be read densely, read the BO straight into dst
        // (no temp tensor, no second copy).
        if (dst.is_contiguous() && plain(self) && plain(dst) && self.dtype() == dst.dtype() &&
            self.sizes() == dst.sizes()) {
            if (const auto p = packed_plan(self)) {
                read_packed(self, *p, dst.data_ptr());
                return dst;
            }
        }
        const_cast<at::Tensor &>(dst).copy_(logical_cpu(self).expand(dst.sizes()));
        return dst;
    }
    const bool same_layout = self.dtype() == dst.dtype() && self.is_contiguous() && dst.is_contiguous() &&
                             self.sizes() == dst.sizes() && plain(self) && plain(dst);
    if (same_layout && !src_qpu) {  // cpu -> qpu
        std::memcpy(dst.data_ptr(), self.data_ptr(), self.nbytes());
        return dst;
    }
    // qpu -> qpu, no overlap and dst contiguous (.contiguous(), slice clone, etc.): read BO to BO directly.
    if (src_qpu && dst.is_contiguous() && plain(self) && plain(dst) && self.dtype() == dst.dtype() &&
        self.sizes() == dst.sizes() && disjoint(self, dst)) {
        if (const auto p = packed_plan(self)) {
            read_packed(self, *p, dst.data_ptr());
            return dst;
        }
    }
    // Otherwise (including qpu -> qpu): read the whole source into CPU memory first, then write. With this order,
    // a copy onto the exact same location (e.g. y[:].copy_(y) with a different dtype or shape) also reads the
    // source before it is overwritten.
    at::Tensor src_cpu = logical_cpu(self);
    if (dst.is_contiguous() && plain(dst)) {
        // Convert and rearrange in CPU memory; write the BO with a single contiguous write.
        at::Tensor staged = src_cpu.to(dst.scalar_type()).expand(dst.sizes()).contiguous();
        std::memcpy(dst.data_ptr(), staged.data_ptr(), dst.nbytes());
    } else {
        write_alias(dst).copy_(src_cpu.expand(dst.sizes()));
    }
    return dst;
}

at::Tensor copy_from_and_resize(const at::Tensor &self, const at::Tensor &dst)
{
    dst.resize_(self.sizes());
    return copy_from(self, dst, false);
}

at::Scalar local_scalar_dense(const at::Tensor &self)
{
    Runtime::get().synchronize();
    check_qpu(self);
    return logical_cpu(self).item();
}

// Resize a storage. If it fits in the current block (allocated rounded up to a size class), keep it;
// otherwise get a new block and move the old contents.
void resize_bytes(const c10::Storage &storage, size_t nbytes)
{
    TORCH_CHECK(storage.resizable(), "storage is not resizable");
    const size_t old = storage.nbytes();
    const auto *cur = static_cast<const Block *>(storage.data_ptr().get_context());
    if (cur != nullptr) {
        Runtime::get().check_storage(storage.data_ptr());
        if (nbytes <= cur->bo.size) {
            storage.unsafeGetStorageImpl()->set_nbytes(nbytes);
            return;
        }
    }
    c10::DataPtr fresh = g_allocator.allocate(nbytes);
    if (old != 0) {
        Runtime::get().synchronize();
        Runtime::get().check_storage(storage.data_ptr());
        read_wc(fresh.get(), storage.data_ptr().get(), std::min(old, nbytes));
    }
    storage.set_data_ptr_noswap(std::move(fresh));
    storage.unsafeGetStorageImpl()->set_nbytes(nbytes);
}

const at::Tensor &resize_(const at::Tensor &self, c10::IntArrayRef size,
                          std::optional<at::MemoryFormat> memory_format)
{
    auto *impl = self.unsafeGetTensorImpl();
    // Leave strides alone if the size is unchanged (same as CPU resize_). The CPU fallback writes in-place results
    // back into views through _copy_from_and_resize on this path, so overwriting with contiguous strides breaks views.
    if (impl->sizes() != size) {
        int64_t numel = 1;
        for (const int64_t d : size) {
            TORCH_CHECK(d >= 0, "resize_: negative size ", size);
            TORCH_CHECK(!c10::mul_overflows(numel, d, &numel), "resize_: size overflows ", size);
        }
        // Grow the storage first. If that fails on the share limit, the tensor shape is left unchanged.
        if (numel > 0) {
            const size_t need = static_cast<size_t>(numel + impl->storage_offset()) * self.element_size();
            if (need > impl->storage().nbytes())
                resize_bytes(impl->storage(), need);
        }
        impl->set_sizes_contiguous(size);
    }
    if (memory_format.has_value() && *memory_format != at::MemoryFormat::Preserve)
        impl->empty_tensor_restride(*memory_format);
    return self;
}

// Switch to an empty storage. The default (set_cpu_) uses the CPU allocator and gets the device wrong.
at::Tensor &set_empty(at::Tensor &self)
{
    c10::Storage st(c10::Storage::use_byte_size_t(), 0, &g_allocator, true);
    return at::native::set_storage_cpu_(self, st, 0, {0}, {});
}

at::Tensor &fill_scalar(at::Tensor &self, const at::Scalar &value)
{
    Runtime::get().synchronize();
    check_qpu(self);
    if (self.numel() != 0)
        write_alias(self).fill_(value);
    return self;
}

at::Tensor &zero(at::Tensor &self)
{
    Runtime::get().synchronize();
    check_qpu(self);
    if (self.numel() == 0)
        return self;
    if (self.is_contiguous())
        std::memset(self.data_ptr(), 0, self.nbytes());
    else
        write_alias(self).zero_();
    return self;
}

}  // namespace

// ---- CPU fallback ----
// Ops registered from Python (qpu_engine/_ops.py) come here via the extension's _call_fallback on unsupported args.

void fallback(const c10::OperatorHandle &op, torch::jit::Stack *stack)
{
    const auto &name = op.schema().operator_name();
    const std::string full = name.overload_name.empty() ? name.name : name.name + "." + name.overload_name;
    TORCH_CHECK_NOT_IMPLEMENTED(g_fallback_enabled.load(), "qpu has no ", full,
                                " kernel and CPU fallback is disabled (QPU_FALLBACK=0)");
    if (Runtime::get().count_fallback(full))
        TORCH_WARN("qpu has no ", full, " kernel; running it on the CPU. This warning is shown once per op");
    Runtime::get().synchronize();
    at::native::cpu_fallback(op, stack);
}

namespace {

// ---- Hooks ----

struct QpuHooks final : at::PrivateUse1HooksInterface {
    bool isBuilt() const override { return true; }
    bool isAvailable() const override { return Runtime::get().state() == State::Attached; }
    const at::Generator &getDefaultGenerator(c10::DeviceIndex) const override
    {
        // Random ops run on the CPU fallback, so share the default CPU generator (torch.manual_seed applies as is).
        return at::detail::getDefaultCPUGenerator();
    }
    at::Device getDeviceFromPtr(void *) const override { return kDevice; }
    bool hasPrimaryContext(c10::DeviceIndex) const override
    {
        return Runtime::get().state() == State::Attached;
    }
    void resizePrivateUse1Bytes(const c10::Storage &storage, size_t newsize) const override
    {
        resize_bytes(storage, newsize);
    }
};

}  // namespace

void register_hooks()
{
    static QpuHooks hooks;
    at::RegisterPrivateUse1HooksInterface(&hooks);
}

}  // namespace qpu

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)
{
    m.impl("empty.memory_format", TORCH_FN(qpu::empty_memory_format));
    m.impl("empty_strided", TORCH_FN(qpu::empty_strided));
    m.impl("as_strided", TORCH_FN(at::native::as_strided_tensorimpl));
    m.impl("view", TORCH_FN(at::native::view));
    m.impl("_reshape_alias", TORCH_FN(at::native::_reshape_alias));
    // View ops with only a CPU kernel and no Composite implementation are the four above and three below (as of
    // 2.15). The fallback would return a copy, not an alias, so writes to the view would not reach the base.
    // All of them only change strides, so use them directly.
    m.impl("unfold", TORCH_FN(at::native::unfold));
    m.impl("view_as_real", TORCH_FN(at::native::view_as_real));
    m.impl("view_as_complex", TORCH_FN(at::native::view_as_complex));
    m.impl("resize_", TORCH_FN(qpu::resize_));
    m.impl("_copy_from", TORCH_FN(qpu::copy_from));
    m.impl("_copy_from_and_resize", TORCH_FN(qpu::copy_from_and_resize));
    m.impl("_local_scalar_dense", TORCH_FN(qpu::local_scalar_dense));
    m.impl("set_.source_Storage", TORCH_FN(at::native::set_));
    m.impl("set_.source_Storage_storage_offset", TORCH_FN(at::native::set_storage_cpu_));
    m.impl("set_.source_Tensor", TORCH_FN(at::native::set_tensor_));
    m.impl("set_", TORCH_FN(qpu::set_empty));
    m.impl("fill_.Scalar", TORCH_FN(qpu::fill_scalar));
    m.impl("zero_", TORCH_FN(qpu::zero));
}

// For _copy_from on a tensor with conj/neg bits, the Conjugate/Negative fallbacks materialize the input with clone,
// and that clone calls _copy_from again, recursing forever (stack overflow). copy_from handles the bits itself, so
// both keys fall through. _copy_from is only called for devices without their own copy kernel (PrivateUse1 etc.),
// so CPU paths are unaffected.
// Ops with a CPU kernel that also have a CompositeExplicitAutograd decomposition (these 11 in PyTorch 2.15). The
// decomposition runs before the backend fallback, so left alone they split into many small ops on qpu, adding round
// trips, and the different float summation order makes bits differ from CPU (seen in layer_norm). Send them
// straight to the CPU kernel. native_layer_norm is taken by a kernel on the Python side (qpu_engine/_ops.py);
// arguments it cannot take go to the same fallback.
TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)
{
    for (const char *op : {"_stack", "_stack.out", "addr", "addr.out", "all.dims", "all.dims_out", "any.dims",
                           "any.dims_out", "linalg__powsum", "native_group_norm"})
        m.impl(op, torch::CppFunction::makeFromBoxedFunction<&qpu::fallback>());
}

TORCH_LIBRARY_IMPL(aten, Conjugate, m)
{
    m.impl("_copy_from", torch::CppFunction::makeFallthrough());
    m.impl("_copy_from_and_resize", torch::CppFunction::makeFallthrough());
}

TORCH_LIBRARY_IMPL(aten, Negative, m)
{
    m.impl("_copy_from", torch::CppFunction::makeFallthrough());
    m.impl("_copy_from_and_resize", torch::CppFunction::makeFallthrough());
}

TORCH_LIBRARY_IMPL(_, PrivateUse1, m)
{
    m.fallback(torch::CppFunction::makeFromBoxedFunction<&qpu::fallback>());
}
