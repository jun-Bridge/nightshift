#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "drm/v3d_drm.h"
#include "internal.h"

/* The low 24 bits of IDENT0 are ASCII "V3D" (little endian). A marker to confirm we did not read some other device. */
#define V3D_IDENT0_MAGIC 0x443356u

static int check_driver_name(int fd)
{
    char name[16] = {0};
    struct drm_version v = {0};
    v.name = name;
    v.name_len = sizeof(name) - 1;
    if (qe_ioctl(fd, DRM_IOCTL_VERSION, &v) != 0)
        return qe_status_from_errno(qe_errno(), QE_ERR_NOT_V3D);
    return strcmp(name, "v3d") == 0 ? QE_OK : QE_ERR_NOT_V3D;
}

/* 1 on success, 0 if the kernel lacks the parameter (EINVAL), negative on other failures. */
static int get_param(int fd, uint32_t param, uint64_t *value)
{
    struct drm_v3d_get_param p = {.param = param};
    if (qe_ioctl(fd, DRM_IOCTL_V3D_GET_PARAM, &p) != 0)
        return qe_errno() == EINVAL ? 0 : QE_ERR_IOCTL;
    *value = p.value;
    return 1;
}

static int get_flag(int fd, uint32_t param, bool *flag)
{
    uint64_t v = 0;
    int r = get_param(fd, param, &v);
    if (r < 0)
        return r;
    *flag = r == 1 && v != 0;
    return QE_OK;
}

static int read_features(int fd, qe_features *f)
{
    uint64_t v = 0;
    int r;

    if ((r = get_param(fd, DRM_V3D_PARAM_V3D_CORE0_IDENT0, &v)) != 1)
        return r < 0 ? r : QE_ERR_IOCTL;
    f->ident0 = (uint32_t)v;
    if ((r = get_param(fd, DRM_V3D_PARAM_V3D_CORE0_IDENT1, &v)) != 1)
        return r < 0 ? r : QE_ERR_IOCTL;
    f->ident1 = (uint32_t)v;

    f->ver_major = (f->ident0 >> 24) & 0xff;
    f->ver_minor = f->ident1 & 0xf;
    f->slices = (f->ident1 >> 4) & 0xf;
    f->qpus_per_slice = (f->ident1 >> 8) & 0xf;
    f->qpu_count = f->slices * f->qpus_per_slice;

    if ((r = get_flag(fd, DRM_V3D_PARAM_SUPPORTS_CSD, &f->supports_csd)) < 0)
        return r;
    if ((r = get_flag(fd, DRM_V3D_PARAM_SUPPORTS_PERFMON, &f->supports_perfmon)) < 0)
        return r;
    if ((r = get_flag(fd, DRM_V3D_PARAM_SUPPORTS_CPU_QUEUE, &f->supports_cpu_queue)) < 0)
        return r;
    if ((r = get_flag(fd, DRM_V3D_PARAM_SUPPORTS_MULTISYNC_EXT, &f->supports_multisync_ext)) < 0)
        return r;

    if ((r = get_param(fd, DRM_V3D_PARAM_MAX_PERF_COUNTERS, &v)) < 0)
        return r;
    f->max_perf_counters = r == 1 ? (uint32_t)v : 0;

    /* Reset counters are values, not flags. 0 is a valid value, so presence is decided by EINVAL alone. */
    if ((r = get_param(fd, DRM_V3D_PARAM_CONTEXT_RESET_COUNTER, &v)) < 0)
        return r;
    f->has_context_reset_counter = r == 1;
    if ((r = get_param(fd, DRM_V3D_PARAM_GLOBAL_RESET_COUNTER, &v)) < 0)
        return r;
    f->has_global_reset_counter = r == 1;
    return QE_OK;
}

static int validate(const qe_features *f)
{
    if ((f->ident0 & 0xffffffu) != V3D_IDENT0_MAGIC)
        return QE_ERR_NOT_V3D;
    if (f->ver_major != 4 || f->ver_minor != 2)
        return QE_ERR_UNSUPPORTED_GPU;
    if (!f->supports_csd)
        return QE_ERR_NO_CSD;
    return QE_OK;
}

int qe_open(const char *path, qe_dev **out)
{
    if (path == NULL || out == NULL)
        return QE_ERR_INVAL;
    *out = NULL;

    int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        qe_set_errno(errno);
        return qe_status_from_errno(errno, QE_ERR_NO_NODE);
    }

    qe_features f = {0};
    int r = check_driver_name(fd);
    if (r == QE_OK)
        r = read_features(fd, &f);
    if (r == QE_OK)
        r = validate(&f);
    if (r != QE_OK) {
        close(fd);
        return r;
    }

    /* Create it already signaled so a wait before anything has been submitted returns at once. */
    struct drm_syncobj_create sc = {.flags = DRM_SYNCOBJ_CREATE_SIGNALED};
    if (qe_ioctl(fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc) != 0) {
        r = qe_status_from_errno(qe_errno(), QE_ERR_IOCTL);
        close(fd);
        return r;
    }

    qe_dev *dev = calloc(1, sizeof(*dev));
    if (dev == NULL) {
        struct drm_syncobj_destroy sd = {.handle = sc.handle};
        (void)qe_ioctl(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
        close(fd);
        return QE_ERR_NOMEM;
    }
    dev->fd = fd;
    dev->features = f;
    dev->syncobj = sc.handle;
    *out = dev;
    return QE_OK;
}

void qe_close(qe_dev *dev)
{
    if (dev == NULL)
        return;
    struct drm_syncobj_destroy sd = {.handle = dev->syncobj};
    (void)qe_ioctl(dev->fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd);
    close(dev->fd);
    free(dev);
}

void qe_forget(qe_dev *dev)
{
    if (dev == NULL)
        return;
    close(dev->fd);
    free(dev);
}

int qe_wait_idle(qe_dev *dev, uint64_t timeout_ns)
{
    if (dev == NULL)
        return QE_ERR_INVAL;
    if (dev->done_seq == dev->submit_seq)
        return QE_OK;
    /* The syncobj wait timeout is an absolute CLOCK_MONOTONIC time. */
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    const int64_t base = (int64_t)now.tv_sec * 1000000000 + now.tv_nsec;
    const int64_t limit = timeout_ns > (uint64_t)(INT64_MAX - base) ? INT64_MAX : base + (int64_t)timeout_ns;
    uint32_t handle = dev->syncobj;
    struct drm_syncobj_wait w = {
        .handles = (uintptr_t)&handle,
        .timeout_nsec = limit,
        .count_handles = 1,
        .flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,
    };
    if (qe_ioctl(dev->fd, DRM_IOCTL_SYNCOBJ_WAIT, &w) != 0)
        return qe_errno() == ETIME || qe_errno() == ETIMEDOUT ? QE_ERR_TIMEOUT : QE_ERR_IOCTL;
    dev->done_seq = dev->submit_seq;
    return QE_OK;
}

uint64_t qe_submit_seq(const qe_dev *dev) { return dev ? dev->submit_seq : 0; }
uint64_t qe_done_seq(const qe_dev *dev) { return dev ? dev->done_seq : 0; }

const qe_features *qe_get_features(const qe_dev *dev) { return dev ? &dev->features : NULL; }

int qe_reset_count(qe_dev *dev, uint64_t *out)
{
    if (dev == NULL || out == NULL)
        return QE_ERR_INVAL;
    uint32_t param;
    if (dev->features.has_context_reset_counter)
        param = DRM_V3D_PARAM_CONTEXT_RESET_COUNTER;
    else if (dev->features.has_global_reset_counter)
        param = DRM_V3D_PARAM_GLOBAL_RESET_COUNTER;
    else
        return QE_ERR_UNSUPPORTED;
    int r = get_param(dev->fd, param, out);
    return r == 1 ? QE_OK : QE_ERR_IOCTL;
}

int qe_global_reset_count(qe_dev *dev, uint64_t *out)
{
    if (dev == NULL || out == NULL)
        return QE_ERR_INVAL;
    if (!dev->features.has_global_reset_counter)
        return QE_ERR_UNSUPPORTED;
    int r = get_param(dev->fd, DRM_V3D_PARAM_GLOBAL_RESET_COUNTER, out);
    return r == 1 ? QE_OK : QE_ERR_IOCTL;
}
