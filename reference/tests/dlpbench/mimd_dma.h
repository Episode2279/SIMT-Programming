#ifndef MIMD_DMA_H
#define MIMD_DMA_H
// Software interface of the MIMD cluster's scratchpad organization (Mimd_cluster DSIDE = 3,
// rtl-common/tcdm): the TCDM aperture and the memory-mapped DMA registers (Common_tcdmDma).
// TCDM_BASE, TCDM_BYTES and DMA_BASE are given by the image builder (tools/lib/kernel_images.py)
// from the experiment's tcdm block; the defaults below are the RTL defaults.
#include <stdint.h>

#ifndef TCDM_BASE
#define TCDM_BASE 0x10000000u
#endif
#ifndef TCDM_BYTES
#define TCDM_BYTES 65536u
#endif
#ifndef DMA_BASE
#define DMA_BASE 0x11000000u
#endif

#define DMA_REG(off) (*(volatile uint32_t *)(DMA_BASE + (off)))
#define DMA_SRC        0x00u
#define DMA_DST        0x04u
#define DMA_ROW_BYTES  0x08u
#define DMA_ROWS       0x0cu
#define DMA_SRC_STRIDE 0x10u
#define DMA_DST_STRIDE 0x14u
#define DMA_CMD        0x18u
#define DMA_DONE       0x1cu
#define DMA_WAIT       0x20u
#define DMA_STATUS     0x24u
#define DMA_ISSUED     0x28u
#define DMA_BCAST      0x2cu

#define MIMD_DMA_INLINE static inline __attribute__((always_inline))

// Push a two-dimensional transfer (rows x row_bytes, strides in bytes; one side in the TCDM, the
// other in external memory; everything a multiple of 4) and return its id. The core's write
// buffer keeps the register stores in order; the read of CMD waits for the store to CMD (same
// word), so the id is that of this command.
MIMD_DMA_INLINE unsigned mimd_dma_2d(uint32_t src, uint32_t dst, uint32_t row_bytes, uint32_t rows,
                                     uint32_t src_stride, uint32_t dst_stride) {
    DMA_REG(DMA_SRC) = src;
    DMA_REG(DMA_DST) = dst;
    DMA_REG(DMA_ROW_BYTES) = row_bytes;
    DMA_REG(DMA_ROWS) = rows;
    DMA_REG(DMA_SRC_STRIDE) = src_stride;
    DMA_REG(DMA_DST_STRIDE) = dst_stride;
    DMA_REG(DMA_CMD) = 0;
    return DMA_REG(DMA_CMD);
}

// Broadcast variant (per-core regions with DMA broadcast, tcdm.dma_broadcast): the inbound transfer is
// written at dst's offset inside its region in every region of region_mask (bit r = core r's region).
// The mask register applies to this one command (the push clears it).
MIMD_DMA_INLINE unsigned mimd_dma_2d_bcast(uint32_t region_mask, uint32_t src, uint32_t dst, uint32_t row_bytes,
                                           uint32_t rows, uint32_t src_stride, uint32_t dst_stride) {
    DMA_REG(DMA_BCAST) = region_mask;
    return mimd_dma_2d(src, dst, row_bytes, rows, src_stride, dst_stride);
}

MIMD_DMA_INLINE unsigned mimd_dma_1d(uint32_t src, uint32_t dst, uint32_t bytes) {
    return mimd_dma_2d(src, dst, bytes, 1, 0, 0);
}

// Wait until the command with the given id has completed (DONE counts completed commands).
MIMD_DMA_INLINE void mimd_dma_wait_id(unsigned id) {
    while ((int)(DMA_REG(DMA_DONE) - id) <= 0) {
    }
}

// Wait until every queued command has completed. The FENCE orders the read behind this core's
// own pending register stores (a load to another word may otherwise pass a buffered store).
MIMD_DMA_INLINE void mimd_dma_wait_all(void) {
    __asm__ volatile ("fence" ::: "memory");
    (void)DMA_REG(DMA_WAIT);
}

MIMD_DMA_INLINE uint32_t mimd_dma_status(void) {
    return DMA_REG(DMA_STATUS);
}

#endif
