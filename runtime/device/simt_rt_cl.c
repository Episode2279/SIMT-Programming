/* The device side of an OpenCL launch.  crt0 calls __simt_start on every hardware thread;
 * the thread looks up the launch descriptor the host wrote and jumps to the launcher of the
 * selected kernel (generated per kernel by simtcc: it loads the arguments once and loops
 * over this thread's work-items with the kernel body inlined). */
#include "simt_cl.h"

/* __simt_launch (declared in simt_cl.h) is not defined in C: the linker script reserves the
 * first bytes of the data region for it, so the compiler cannot assume anything about its
 * contents -- the host writes them before each launch. */

typedef void (*simt_launcher)(const simt_launch_t *launch, unsigned tid);

int __simt_start(unsigned tid) {
    const simt_launch_t *launch = &__simt_launch;
    simt_roi_begin();                   /* statistics count from here (all threads write the same mark) */
    if (tid < launch->threads) ((simt_launcher)launch->entry)(launch, tid);
    return 0;
}
