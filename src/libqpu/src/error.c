#include <errno.h>
#include <sys/ioctl.h>

#include "internal.h"

static _Thread_local int last_errno;

void qe_set_errno(int err) { last_errno = err; }

int qe_errno(void) { return last_errno; }

int qe_ioctl(int fd, unsigned long request, void *arg)
{
    int ret;
    do {
        ret = ioctl(fd, request, arg);
    } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
    if (ret == -1) {
        last_errno = errno;
        return -1;
    }
    return 0;
}

int qe_status_from_errno(int err, int fallback)
{
    switch (err) {
    case EACCES:
    case EPERM:
        return QE_ERR_PERM;
    case ENOENT:
    case ENODEV:
    case ENXIO:
        return QE_ERR_NO_NODE;
    case ENOMEM:
    case ENOSPC:
        return QE_ERR_NOMEM;
    default:
        return fallback;
    }
}

const char *qe_strerror(int status)
{
    switch (status) {
    case QE_OK: return "ok";
    case QE_ERR_NO_NODE: return "no such device node";
    case QE_ERR_PERM: return "permission denied";
    case QE_ERR_NOT_V3D: return "device is not v3d";
    case QE_ERR_UNSUPPORTED_GPU: return "V3D version is not 4.2";
    case QE_ERR_NO_CSD: return "kernel does not support compute submission";
    case QE_ERR_IOCTL: return "ioctl failed";
    case QE_ERR_NOMEM: return "out of memory";
    case QE_ERR_TIMEOUT: return "timed out";
    case QE_ERR_INVAL: return "invalid argument";
    case QE_ERR_UNSUPPORTED: return "not supported by this kernel";
    default: return "unknown error";
    }
}
