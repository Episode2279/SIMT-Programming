/* A program image for the SIMT device: what simtcc produces and the host loads.
 *
 * <name>.simt is a small text manifest, <name>.img the bytes of the loadable segments:
 *
 *     simt-image 1
 *     config p4n16
 *     mode cl                         (or: bare)
 *     image prog.img
 *     segment <addr> <offset> <size>  bytes [offset, offset+size) of the .img go to <addr>
 *     zero <addr> <size>              .bss
 *     launch <addr>                   address of the launch descriptor (mode cl)
 *     kernel <name> <entry1d> <entrynd> <nargs> <kinds>
 *                                     kinds: one letter per argument, p pointer, i integer, f float
 */
#ifndef SIMT_IMAGE_H
#define SIMT_IMAGE_H
#include <stddef.h>
#include <stdint.h>
#include "simt_device.h"
#include "simt_launch.h"

typedef struct {
    char name[96];
    uint32_t entry_1d, entry_nd;
    int nargs;
    char kinds[SIMT_MAX_ARGS + 1];
} simt_kernel_info;

typedef struct {
    char config[64], mode[16], dir[1024];
    uint32_t launch;
    int nsegments;
    struct { uint32_t addr, size; uint8_t *data; } segments[8];
    int nzeros;
    struct { uint32_t addr, size; } zeros[8];
    int nkernels;
    simt_kernel_info *kernels;
} simt_image;

/* Returns 0 on success; on failure writes a message to error. */
int simt_image_load(const char *manifest_path, simt_image *image, char *error, size_t error_size);
void simt_image_free(simt_image *image);
/* Copy the segments into device memory and clear .bss. */
int simt_image_install(simt_device *device, const simt_image *image);

#endif
