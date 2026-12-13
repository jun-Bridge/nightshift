/* Recorded job list. Each job holds an encoded CSD config and a range of BO handles; all handles share one array. */
#include <stdlib.h>
#include <string.h>

#include "internal.h"

typedef struct {
    uint32_t cfg[7];
    uint32_t perfmon_id;
    uint32_t bo_first; /* start index in the handles array */
    uint32_t bo_count;
} entry;

struct qe_joblist {
    entry *jobs;
    uint32_t count, cap;
    uint32_t *handles;
    uint32_t handle_count, handle_cap;
};

int qe_joblist_create(qe_joblist **out)
{
    if (out == NULL)
        return QE_ERR_INVAL;
    *out = calloc(1, sizeof(qe_joblist));
    return *out ? QE_OK : QE_ERR_NOMEM;
}

void qe_joblist_destroy(qe_joblist *list)
{
    if (list == NULL)
        return;
    free(list->jobs);
    free(list->handles);
    free(list);
}

/* Grows the array by doubling. Returns QE_ERR_NOMEM if the size computation overflows. */
static int grow(void **buf, uint32_t *cap, uint32_t need, size_t elem)
{
    if (need <= *cap)
        return QE_OK;
    uint64_t n = *cap ? *cap : 16;
    while (n < need)
        n *= 2;
    if (n > UINT32_MAX || n * elem > SIZE_MAX / 2)
        return QE_ERR_NOMEM;
    void *p = realloc(*buf, (size_t)n * elem);
    if (p == NULL)
        return QE_ERR_NOMEM;
    *buf = p;
    *cap = (uint32_t)n;
    return QE_OK;
}

int qe_joblist_add(qe_joblist *list, const qe_csd_job *job)
{
    if (list == NULL || job == NULL || job->bo_count == 0 || job->bo_handles == NULL)
        return QE_ERR_INVAL;
    if (list->handle_count > UINT32_MAX - job->bo_count)
        return QE_ERR_NOMEM;
    entry e = {.perfmon_id = job->perfmon_id, .bo_first = list->handle_count, .bo_count = job->bo_count};
    int status = qe_csd_encode(job, e.cfg);
    if (status != QE_OK)
        return status;
    status = grow((void **)&list->jobs, &list->cap, list->count + 1, sizeof(entry));
    if (status == QE_OK)
        status = grow((void **)&list->handles, &list->handle_cap, list->handle_count + job->bo_count,
                      sizeof(uint32_t));
    if (status != QE_OK)
        return status;
    memcpy(list->handles + list->handle_count, job->bo_handles, job->bo_count * sizeof(uint32_t));
    list->handle_count += job->bo_count;
    list->jobs[list->count++] = e;
    return QE_OK;
}

uint32_t qe_joblist_count(const qe_joblist *list) { return list ? list->count : 0; }

int qe_joblist_submit(qe_dev *dev, const qe_joblist *list, uint32_t first, uint32_t count, uint32_t *submitted)
{
    if (submitted)
        *submitted = 0;
    if (dev == NULL || list == NULL || first > list->count || count > list->count - first)
        return QE_ERR_INVAL;
    if (!dev->features.supports_csd)
        return QE_ERR_NO_CSD;
    for (uint32_t i = 0; i < count; i++) {
        const entry *e = &list->jobs[first + i];
        int status = qe_submit_encoded(dev, e->cfg, list->handles + e->bo_first, e->bo_count, e->perfmon_id);
        if (status != QE_OK)
            return status;
        if (submitted)
            *submitted = i + 1;
    }
    return QE_OK;
}
