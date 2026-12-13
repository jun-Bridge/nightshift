#ifndef QPU_INTERNAL_H
#define QPU_INTERNAL_H

#include "qpu.h"

struct qe_dev {
    int fd;
    qe_features features;
    uint32_t syncobj;    /* out_sync of every CSD submit. Signals completion of the last job */
    uint64_t submit_seq; /* incremented on every submit */
    uint64_t done_seq;   /* catches up to submit_seq when qe_wait_idle succeeds */
};

/* Submits one encoded CSD config (shared by qe_submit_csd and job lists). The caller does the checks. */
int qe_submit_encoded(qe_dev *dev, const uint32_t cfg[7], const uint32_t *handles, uint32_t count,
                      uint32_t perfmon_id);
/* Retries the ioctl on EINTR/EAGAIN and stores errno in qe_errno() on failure. Returns 0 on success, -1 on failure. */
int qe_ioctl(int fd, unsigned long request, void *arg);
void qe_set_errno(int err);
/* Maps errno to qe_status. Only permission, not-found and memory errors are split out; the rest map to fallback. */
int qe_status_from_errno(int err, int fallback);

#endif
