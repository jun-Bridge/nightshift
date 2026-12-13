/* CSD job configuration and submission. The cfg layout follows Mesa src/broadcom/common/v3d_csd.h and
 * the v3d_launch_grid computation in src/gallium/drivers/v3d/v3dx_draw.c (V3D 4.2 path). */
#include <stddef.h>
#include <stdint.h>

#include "drm/v3d_drm.h"
#include "internal.h"

#define CFG012_WG_COUNT_SHIFT 16
#define CFG3_BATCHES_PER_SG_M1_SHIFT 12
#define CFG3_WGS_PER_SG_SHIFT 8
#define CFG3_WG_SIZE_SHIFT 0
#define CSD_FLAGS_ALL (QE_CSD_THREADING | QE_CSD_SINGLE_SEG | QE_CSD_PROPAGATE_NANS)

static uint32_t div_round_up(uint32_t a, uint32_t b)
{
    return (a + b - 1) / b;
}

int qe_csd_encode(const qe_csd_job *job, uint32_t cfg[7])
{
    if (job == NULL || cfg == NULL)
        return QE_ERR_INVAL;
    if (job->wg_size < 1 || job->wg_size > 256 || job->wgs_per_sg < 1 || job->wgs_per_sg > 16)
        return QE_ERR_INVAL;
    if ((job->shader_addr & 7) != 0 || (job->uniforms_addr & 3) != 0 ||
        (job->flags & ~CSD_FLAGS_ALL) != 0)
        return QE_ERR_INVAL;

    uint64_t num_wgs = 1;
    for (int i = 0; i < 3; i++) {
        if (job->wg_count[i] < 1 || job->wg_count[i] > 0xffff)
            return QE_ERR_INVAL;
        num_wgs *= job->wg_count[i];
        cfg[i] = job->wg_count[i] << CFG012_WG_COUNT_SHIFT;
    }

    uint32_t batches_per_sg = div_round_up(job->wgs_per_sg * job->wg_size, 16);
    uint64_t whole_sgs = num_wgs / job->wgs_per_sg;
    uint64_t rem_wgs = num_wgs - whole_sgs * job->wgs_per_sg;
    uint64_t num_batches = batches_per_sg * whole_sgs + (rem_wgs * job->wg_size + 15) / 16;
    if (num_batches > UINT32_MAX)
        return QE_ERR_INVAL;

    /* 16 workgroups and 256 invocations are written as 0 in the field (& 0xf, & 0xff). */
    cfg[3] = ((job->wgs_per_sg & 0xf) << CFG3_WGS_PER_SG_SHIFT) |
             ((batches_per_sg - 1) << CFG3_BATCHES_PER_SG_M1_SHIFT) |
             ((job->wg_size & 0xff) << CFG3_WG_SIZE_SHIFT);
    /* V3D 4.2 takes the batch count minus 1. */
    cfg[4] = (uint32_t)num_batches - 1;
    cfg[5] = job->shader_addr | job->flags;
    cfg[6] = job->uniforms_addr;
    return QE_OK;
}

int qe_submit_csd(qe_dev *dev, const qe_csd_job *job)
{
    if (dev == NULL || job == NULL || job->bo_count == 0 || job->bo_handles == NULL)
        return QE_ERR_INVAL;
    if (!dev->features.supports_csd)
        return QE_ERR_NO_CSD;

    uint32_t cfg[7];
    int status = qe_csd_encode(job, cfg);
    if (status != QE_OK)
        return status;
    return qe_submit_encoded(dev, cfg, job->bo_handles, job->bo_count, job->perfmon_id);
}

int qe_submit_encoded(qe_dev *dev, const uint32_t cfg[7], const uint32_t *handles, uint32_t count,
                      uint32_t perfmon_id)
{
    struct drm_v3d_submit_csd submit = {0};
    for (int i = 0; i < 7; i++)
        submit.cfg[i] = cfg[i];
    submit.bo_handles = (uintptr_t)handles;
    submit.bo_handle_count = count;
    /* Start only after the previous job (including its cache flush job) has finished. Without this, back-to-back
     * jobs on the same fd can miss or lose what the previous job wrote (observed: a pack job's output was corrupted). */
    submit.in_sync = dev->syncobj;
    submit.out_sync = dev->syncobj;
    submit.perfmon_id = perfmon_id;
    if (qe_ioctl(dev->fd, DRM_IOCTL_V3D_SUBMIT_CSD, &submit) != 0)
        return qe_status_from_errno(qe_errno(), QE_ERR_IOCTL);
    dev->submit_seq++;
    return QE_OK;
}
