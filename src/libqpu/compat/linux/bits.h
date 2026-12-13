/* Minimal stand-in for kernel headers without linux/bits.h (e.g. 6.1 on bookworm). Written for this repository.
 * The pinned drm_mode.h only includes it and uses __GENMASK in macro bodies. libqpu never expands those macros.
 * The Makefile adds it with -idirafter, so a system linux/bits.h, if present, is used first. */
#ifndef QPU_COMPAT_LINUX_BITS_H
#define QPU_COMPAT_LINUX_BITS_H
#ifndef _LINUX_BITS_H
#define _LINUX_BITS_H
#define __GENMASK(h, l) ((~0UL << (l)) & (~0UL >> (8 * sizeof(unsigned long) - 1 - (h))))
#define __GENMASK_ULL(h, l) ((~0ULL << (l)) & (~0ULL >> (8 * sizeof(unsigned long long) - 1 - (h))))
#endif
#endif
