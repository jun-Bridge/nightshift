#include <errno.h>
#include <stddef.h>
#include <sys/mman.h>

#include "drm/v3d_drm.h"
#include "internal.h"

static void gem_close(int fd, uint32_t handle)
{
    struct drm_gem_close c = {.handle = handle};
    /* A failed close cannot be undone. Only leave errno set so the caller can see it. */
    (void)qe_ioctl(fd, DRM_IOCTL_GEM_CLOSE, &c);
}

int qe_bo_alloc(qe_dev *dev, uint32_t size, qe_bo *out)
{
    if (dev == NULL || out == NULL || size == 0)
        return QE_ERR_INVAL;

    struct drm_v3d_create_bo create = {.size = size};
    if (qe_ioctl(dev->fd, DRM_IOCTL_V3D_CREATE_BO, &create) != 0)
        return qe_status_from_errno(qe_errno(), QE_ERR_IOCTL);

    struct drm_v3d_mmap_bo map = {.handle = create.handle};
    if (qe_ioctl(dev->fd, DRM_IOCTL_V3D_MMAP_BO, &map) != 0) {
        int status = qe_status_from_errno(qe_errno(), QE_ERR_IOCTL);
        gem_close(dev->fd, create.handle);
        return status;
    }

    void *ptr = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd, (off_t)map.offset);
    if (ptr == MAP_FAILED) {
        qe_set_errno(errno);
        int status = qe_status_from_errno(errno, QE_ERR_IOCTL);
        gem_close(dev->fd, create.handle);
        return status;
    }

    out->handle = create.handle;
    out->gpu_addr = create.offset;
    out->size = size;
    out->cpu_ptr = ptr;
    return QE_OK;
}

int qe_bo_free(qe_dev *dev, qe_bo *bo)
{
    if (dev == NULL || bo == NULL || bo->cpu_ptr == NULL)
        return QE_ERR_INVAL;
    int status = QE_OK;
    if (munmap(bo->cpu_ptr, bo->size) != 0) {
        qe_set_errno(errno);
        status = QE_ERR_INVAL;
    }
    struct drm_gem_close c = {.handle = bo->handle};
    if (qe_ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &c) != 0)
        status = QE_ERR_IOCTL;
    *bo = (qe_bo){0};
    return status;
}

int qe_bo_close_handle(qe_dev *dev, qe_bo *bo)
{
    if (dev == NULL || bo == NULL || bo->handle == 0)
        return QE_ERR_INVAL;
    struct drm_gem_close c = {.handle = bo->handle};
    int status = qe_ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &c) != 0 ? QE_ERR_IOCTL : QE_OK;
    *bo = (qe_bo){0};
    return status;
}

int qe_bo_wait(qe_dev *dev, const qe_bo *bo, uint64_t timeout_ns)
{
    if (dev == NULL || bo == NULL)
        return QE_ERR_INVAL;
    struct drm_v3d_wait_bo w = {.handle = bo->handle, .timeout_ns = timeout_ns};
    if (qe_ioctl(dev->fd, DRM_IOCTL_V3D_WAIT_BO, &w) != 0)
        return qe_errno() == ETIME || qe_errno() == ETIMEDOUT ? QE_ERR_TIMEOUT : QE_ERR_IOCTL;
    return QE_OK;
}
