/* libqpu public API. */
#ifndef QPU_H
#define QPU_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    QE_OK = 0,
    QE_ERR_NO_NODE = -1,         /* no device at the path */
    QE_ERR_PERM = -2,            /* permission denied (EACCES/EPERM) */
    QE_ERR_NOT_V3D = -3,         /* the opened node's driver is not v3d */
    QE_ERR_UNSUPPORTED_GPU = -4, /* V3D version is not 4.2 */
    QE_ERR_NO_CSD = -5,          /* kernel does not support compute submission */
    QE_ERR_IOCTL = -6,           /* other ioctl failure, cause in qe_errno() */
    QE_ERR_NOMEM = -7,           /* memory or GPU buffer allocation failed */
    QE_ERR_TIMEOUT = -8,         /* wait timed out */
    QE_ERR_INVAL = -9,           /* invalid argument */
    QE_ERR_UNSUPPORTED = -10,    /* feature not available in this kernel */
} qe_status;

typedef struct {
    uint32_t ident0;
    uint32_t ident1;
    uint32_t ver_major;
    uint32_t ver_minor;
    uint32_t slices;
    uint32_t qpus_per_slice;
    uint32_t qpu_count;
    bool supports_csd;
    bool supports_perfmon;
    bool supports_cpu_queue;
    bool supports_multisync_ext;
    bool has_context_reset_counter;
    bool has_global_reset_counter;
    uint32_t max_perf_counters;
} qe_features;

typedef struct {
    uint32_t handle;
    uint32_t gpu_addr;
    uint32_t size;
    void *cpu_ptr;
} qe_bo;

typedef struct qe_dev qe_dev;

/* Opens the render node and checks it is v3d 4.2 with CSD support. On failure closes the node and returns < 0. */
int qe_open(const char *path, qe_dev **out);
void qe_close(qe_dev *dev);
/* For fork children: closes only the fd and frees the struct. The open file is shared with the parent, so syncobj and
 * GEM handles are left alone. */
void qe_forget(qe_dev *dev);
const qe_features *qe_get_features(const qe_dev *dev);

int qe_bo_alloc(qe_dev *dev, uint32_t size, qe_bo *out);
int qe_bo_free(qe_dev *dev, qe_bo *bo);
/* Waits until every GPU job that references this buffer has finished. */
int qe_bo_wait(qe_dev *dev, const qe_bo *bo, uint64_t timeout_ns);

/* One CSD (compute) job. Field meanings match Mesa src/broadcom/common/v3d_csd.h. */
enum {
    QE_CSD_THREADING = 1u << 0,      /* 4-thread kernel */
    QE_CSD_SINGLE_SEG = 1u << 1,     /* kernel without a last thread-switch signal */
    QE_CSD_PROPAGATE_NANS = 1u << 2, /* always set by Mesa on V3D 4.x */
};

typedef struct {
    uint32_t wg_count[3];   /* workgroup count x, y, z (each 1..65535) */
    uint32_t wg_size;       /* invocations per workgroup (1..256) */
    uint32_t wgs_per_sg;    /* workgroups per supergroup (1..16) */
    uint32_t shader_addr;   /* GPU address of the kernel's first instruction (8-byte aligned) */
    uint32_t uniforms_addr; /* GPU address of the uniform stream (4-byte aligned) */
    uint32_t flags;         /* QE_CSD_* */
    const uint32_t *bo_handles; /* every buffer the job reads or writes */
    uint32_t bo_count;
    uint32_t perfmon_id;    /* perfmon id passed to the kernel, 0 for none */
} qe_csd_job;

/* Closes only the GEM handle and leaves the mapping alone. For callers that replaced the mapping with anonymous
 * memory before release. */
int qe_bo_close_handle(qe_dev *dev, qe_bo *bo);

/* Translates a job into SUBMIT_CSD cfg[7]. Does not touch the GPU. */
int qe_csd_encode(const qe_csd_job *job, uint32_t cfg[7]);
/* Submits a job without waiting on the CPU. Jobs on the same fd run in submit order, and each starts only after the
 * previous one has finished, cache flush included (in_sync), so a job can read what the previous one wrote. */
int qe_submit_csd(qe_dev *dev, const qe_csd_job *job);
/* Recorded job list (compile path). Recorded once and resubmitted unchanged on every call.
 * CSD configs are pre-encoded and BO handles copied, so a submit is just the ioctls. Built independently of any
 * device; the handles must belong to the submitting device. */
typedef struct qe_joblist qe_joblist;
int qe_joblist_create(qe_joblist **out);
void qe_joblist_destroy(qe_joblist *list);
/* Appends one job (same checks as qe_submit_csd). The list does not keep the job pointer. */
int qe_joblist_add(qe_joblist *list, const qe_csd_job *job);
uint32_t qe_joblist_count(const qe_joblist *list);
/* Submits count jobs starting at first, back to back with no waits (same ordering and visibility as qe_submit_csd).
 * Stops at the first failure and returns its status. Stores the count actually submitted in *submitted (may be NULL). */
int qe_joblist_submit(qe_dev *dev, const qe_joblist *list, uint32_t first, uint32_t count, uint32_t *submitted);
/* Waits until all jobs submitted so far have finished (checks only the last job's syncobj). Timeout: QE_ERR_TIMEOUT. */
int qe_wait_idle(qe_dev *dev, uint64_t timeout_ns);
/* Submit sequence number (incremented per submit) and the completed number confirmed by a successful qe_wait_idle.
 * done ≤ submit. */
uint64_t qe_submit_seq(const qe_dev *dev);
uint64_t qe_done_seq(const qe_dev *dev);

/* Reset count. Uses the per-fd counter if present, else the global one. QE_ERR_UNSUPPORTED if neither exists. */
int qe_reset_count(qe_dev *dev, uint64_t *out);
/* Global reset count (includes resets caused by other processes). QE_ERR_UNSUPPORTED if there is no counter. */
int qe_global_reset_count(qe_dev *dev, uint64_t *out);

const char *qe_strerror(int status);
/* errno of the last failed system call on this thread. */
int qe_errno(void);

#ifdef __cplusplus
}
#endif

#endif
