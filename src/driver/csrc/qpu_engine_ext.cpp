// Python boundary of the qpu-engine PyTorch plugin. Device registration and ops live in ops.cpp, state in runtime.cpp.
// Built by the plugin build step (tools/build_plugin.py).
#include <torch/extension.h>
#include <torch/version.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/jit/python/pybind_utils.h>
#include <ATen/ScalarOps.h>

#include <pthread.h>

#include <complex>
#include <memory>
#include <stdexcept>
#include <string>

#include "qpu.h"
#include "runtime.h"

namespace qpu {
void fallback(const c10::OperatorHandle &op, torch::jit::Stack *stack);
}

namespace {

using qpu::Runtime;
using qpu::State;
using release_gil = py::call_guard<py::gil_scoped_release>;

struct DevCloser {
    void operator()(qe_dev *dev) const { qe_close(dev); }
};
using DevPtr = std::unique_ptr<qe_dev, DevCloser>;

py::dict build_info()
{
    py::dict d;
    d["torch"] = std::to_string(TORCH_VERSION_MAJOR) + "." + std::to_string(TORCH_VERSION_MINOR) + "." +
                 std::to_string(TORCH_VERSION_PATCH);
    d["python"] = PY_VERSION;
    d["cxx11_abi"] = static_cast<bool>(_GLIBCXX_USE_CXX11_ABI);
    d["libqpu"] = "static";
    return d;
}

// Open the render node, read part of the feature table, close it. Independent of runtime state.
py::dict probe(const std::string &node)
{
    qe_dev *raw = nullptr;
    const int status = qe_open(node.c_str(), &raw);
    if (status != QE_OK)
        throw std::runtime_error("qe_open(" + node + "): " + qe_strerror(status));
    const DevPtr dev(raw);
    const qe_features *f = qe_get_features(dev.get());
    py::dict d;
    d["ver"] = std::to_string(f->ver_major) + "." + std::to_string(f->ver_minor);
    d["qpu_count"] = f->qpu_count;
    d["csd"] = f->supports_csd;
    return d;
}

const char *state_name(State s)
{
    switch (s) {
    case State::Detached: return "detached";
    case State::Attached: return "attached";
    case State::Withdrawn: return "withdrawn";
    case State::Forked: return "forked";
    }
    return "?";
}

// Attach hook: the first qpu tensor calls the Python attach procedure. The hook never raises (it records a reason).
void set_attach_hook(py::object fn)
{
    PyObject *obj = fn.release().ptr();  // held until the process exits
    Runtime::get().set_attach_hook([obj] {
        py::gil_scoped_acquire gil;
        PyObject *r = PyObject_CallNoArgs(obj);
        if (r == nullptr)
            PyErr_WriteUnraisable(obj);
        Py_XDECREF(r);
    });
}

py::dict stats()
{
    py::dict fallback;
    for (const auto &[op, n] : Runtime::get().fallback_counts())
        fallback[py::str(op)] = n;
    py::dict d;
    d["fallback"] = fallback;
    d["resets"] = Runtime::get().resets();
    return d;
}

// Dispatch list built by a plan: tuples of (wg_count(3), wg_size, wgs_per_sg, flags, uniforms, refs).
std::vector<qpu::LaunchJob> to_jobs(const py::list &jobs)
{
    std::vector<qpu::LaunchJob> out;
    out.reserve(jobs.size());
    for (const auto &item : jobs) {
        auto t = item.cast<py::tuple>();
        if (t.size() != 6)
            throw std::invalid_argument("a job is (wg_count, wg_size, wgs_per_sg, flags, uniforms, refs)");
        qpu::LaunchJob j{};
        auto wg = t[0].cast<py::tuple>();
        for (int d = 0; d < 3; d++)
            j.wg_count[d] = wg[d].cast<uint32_t>();
        j.wg_size = t[1].cast<uint32_t>();
        j.wgs_per_sg = t[2].cast<uint32_t>();
        j.flags = t[3].cast<uint32_t>();
        for (const auto &v : t[4].cast<py::list>())
            j.uniforms.push_back(static_cast<uint32_t>(v.cast<int64_t>() & 0xFFFFFFFF));
        for (const auto &v : t[5].cast<py::sequence>())
            j.refs.push_back(static_cast<uint32_t>(v.cast<int64_t>() & 0xFFFFFFFF));
        out.push_back(std::move(j));
    }
    return out;
}

// Call the C++ CPU fallback (warnings, stats, QPU_FALLBACK included) by aten op name and overload. Same shape as
// torch's _dispatch_call_boxed. A Python number passed in a Tensor slot (e.g. other=1.0 in add_.Tensor) becomes a
// 0-dim CPU "wrapped number" tensor, as the dispatcher does. Wrapped numbers have scalar priority in dtype promotion,
// so the CPU result matches a direct call.
py::object wrap_number(const c10::Argument &arg, const py::handle &obj)
{
    if (arg.type()->kind() != c10::TypeKind::TensorType)
        return py::reinterpret_borrow<py::object>(obj);
    c10::Scalar s;
    if (PyBool_Check(obj.ptr()))
        s = c10::Scalar(obj.cast<bool>());
    else if (PyLong_Check(obj.ptr()))
        s = c10::Scalar(obj.cast<int64_t>());
    else if (PyFloat_Check(obj.ptr()))
        s = c10::Scalar(obj.cast<double>());
    else if (PyComplex_Check(obj.ptr()))
        s = c10::Scalar(c10::complex<double>(obj.cast<std::complex<double>>()));
    else
        return py::reinterpret_borrow<py::object>(obj);
    at::Tensor t = c10::scalar_to_tensor(s);
    t.unsafeGetTensorImpl()->set_wrapped_number(true);
    return py::cast(t);
}

py::object call_fallback(const std::string &name, const std::string &overload, py::args args,
                         const py::kwargs &kwargs)
{
    // No namespace in the name means aten. Quantized ops (qpu_engine::qconv2d etc.) come with their namespace.
    const std::string qualified = name.find("::") == std::string::npos ? "aten::" + name : name;
    const auto op = c10::Dispatcher::singleton().findSchemaOrThrow(qualified.c_str(), overload.c_str());
    const auto &schema_args = op.schema().arguments();
    py::tuple pos(args.size());
    for (size_t i = 0; i < args.size(); i++)
        pos[i] = i < schema_args.size() ? wrap_number(schema_args[i], args[i]) : args[i];
    py::kwargs kw;
    for (auto item : kwargs) {
        const auto key = item.first.cast<std::string>();
        const auto idx = op.schema().argumentIndexWithName(key);
        kw[item.first] = idx ? wrap_number(schema_args[*idx], item.second) : item.second;
    }
    auto stack = torch::jit::createStackForSchema(op.schema(), pos, kw, std::nullopt);
    {
        py::gil_scoped_release no_gil;
        qpu::fallback(op, &stack);
    }
    return torch::jit::createPyObjectForStack(std::move(stack));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.doc() = "qpu-engine plugin";
    qpu::register_hooks();
    pthread_atfork([] { Runtime::get().before_fork(); }, [] { Runtime::get().after_fork_parent(); },
                   [] { Runtime::get().after_fork_child(); });
    // Pass Python exceptions raised inside ops (python_error) through unchanged from this module's functions too.
    py::register_local_exception_translator([](std::exception_ptr p) {
        try {
            if (p)
                std::rethrow_exception(p);
        } catch (python_error &e) {
            e.restore();
        }
    });

    m.def("build_info", &build_info, "PyTorch and Python versions built against");
    m.def("probe", &probe, py::arg("node"), "Open the render node and read the V3D version and QPU count");

    m.def("_set_error_types", [](py::object unavailable, py::object reset) {
        qpu::set_error_types(unavailable.ptr(), reset.ptr());
    });
    m.def("_set_attach_hook", &set_attach_hook);
    m.def("_open", [](const std::string &node, uint64_t share) { Runtime::get().open(node, share); },
          py::arg("node"), py::arg("share"), release_gil());
    m.def("_withdraw", [](const std::string &reason) { Runtime::get().withdraw(reason); }, py::arg("reason"),
          release_gil());
    m.def("_set_reason", [](const std::string &reason, const std::string &detail) {
        Runtime::get().set_reason(reason, detail);
    });
    m.def("_state", [] { return state_name(Runtime::get().state()); });
    m.def("_reason", [] { return Runtime::get().reason(); });
    m.def("_generation", [] { return Runtime::get().generation(); });
    m.def("_synchronize", [] { Runtime::get().synchronize(); }, release_gil());
    m.def("_mem_info", [] {
        const qpu::MemInfo i = Runtime::get().mem_info();
        return py::make_tuple(i.share, i.allocated, i.reserved);
    });
    m.def("_empty_cache", [] { Runtime::get().empty_cache(); }, release_gil());
    m.def("_stats", &stats);
    m.def("_set_fallback_enabled", [](bool on) { qpu::g_fallback_enabled.store(on); });
    m.def("_round_size", &qpu::round_size);
    m.def("_begin_op", [] { Runtime::get().begin_op(); });
    m.def("_end_op", [] { Runtime::get().end_op(); });
    m.def("_host", [](const py::bytes &data) {
        const std::string s = data;
        return Runtime::get().host_data(s.data(), s.size());
    }, py::arg("data"), "Write CPU data (tables, constants) into the arena and return its GPU address");
    m.def("_launch", [](const std::string &name, const std::string &key, const py::bytes &binary,
                        const py::list &jobs) {
        auto js = to_jobs(jobs);
        Runtime::get().launch(name, key, binary, js);
    }, py::arg("name"), py::arg("key"), py::arg("binary"), py::arg("jobs"));
    // Recorded graphs. Python (qpu_engine/_compile.py) passes in the graph layer's recording.
    m.def("_graph_new", [](size_t arena_bytes, size_t const_bytes) {
        uint32_t arena = 0, consts = 0;
        const uint64_t id = Runtime::get().graph_new(arena_bytes, const_bytes, &arena, &consts);
        return py::make_tuple(id, arena, consts);
    }, py::arg("arena_bytes"), py::arg("const_bytes"), "New graph recording: (id, arena addr, constant area addr)");
    m.def("_graph_write", [](uint64_t id, size_t offset, const py::bytes &data) {
        Runtime::get().graph_write(id, offset, std::string(data));
    }, py::arg("id"), py::arg("offset"), py::arg("data"));
    m.def("_graph_jobs", [](uint64_t id, int which, const py::list &steps) {
        std::vector<Runtime::GraphStep> v;
        v.reserve(steps.size());
        for (const auto &item : steps) {
            auto t = item.cast<py::tuple>();
            if (t.size() != 4)
                throw std::invalid_argument("a step is (name, source key, binary, jobs)");
            Runtime::GraphStep st;
            st.name = t[0].cast<std::string>();
            st.key = t[1].cast<std::string>();
            st.binary = t[2].cast<std::string>();
            st.jobs = to_jobs(t[3].cast<py::list>());
            v.push_back(std::move(st));
        }
        Runtime::get().graph_jobs(id, which, v);
    }, py::arg("id"), py::arg("which"), py::arg("steps"), "Record job list which (0 setup, 1 run)");
    m.def("_graph_submit", [](uint64_t id, int which) { Runtime::get().graph_submit(id, which); },
          py::arg("id"), py::arg("which"), "Submit a recorded job list without waiting");
    m.def("_graph_free", [](uint64_t id) { Runtime::get().graph_free(id); }, py::arg("id"));
    m.def("_addr", [](const at::Tensor &t) -> uint32_t {
        if (t.device().type() != c10::DeviceType::PrivateUse1)
            throw std::invalid_argument("not a qpu tensor");
        if (!t.has_storage() || t.storage().nbytes() == 0)
            return 0;
        return Runtime::get().gpu_addr(t.storage().data_ptr(), t.data_ptr());
    }, py::arg("tensor"), "GPU address of the tensor's first element");
    m.def("_call_fallback", &call_fallback, "Run an op (aten if no namespace) through the CPU fallback");
    m.def("_fallback_enabled", [] { return qpu::g_fallback_enabled.load(); });
}
