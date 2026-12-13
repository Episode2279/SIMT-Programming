#include "simt_image.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fail(char *error, size_t size, const char *what, const char *detail) {
    if (error && size) snprintf(error, size, "%s%s%s", what, detail ? ": " : "", detail ? detail : "");
    return -1;
}

int simt_image_load(const char *manifest_path, simt_image *image, char *error, size_t error_size) {
    memset(image, 0, sizeof *image);
    FILE *manifest = fopen(manifest_path, "r");
    if (!manifest) return fail(error, error_size, "cannot open image manifest", manifest_path);
    snprintf(image->dir, sizeof image->dir, "%s", manifest_path);
    char *slash = strrchr(image->dir, '/');
    if (slash) *slash = 0; else strcpy(image->dir, ".");

    char line[512], image_name[256] = "";
    int version = 0, capacity = 0, status = 0;
    while (!status && fgets(line, sizeof line, manifest)) {
        char name[96], kinds[64];
        unsigned a, b, c;
        if (sscanf(line, "simt-image %d", &version) == 1) continue;
        if (sscanf(line, "config %63s", image->config) == 1) continue;
        if (sscanf(line, "mode %15s", image->mode) == 1) continue;
        if (sscanf(line, "image %255s", image_name) == 1) continue;
        if (sscanf(line, "launch %x", &a) == 1) { image->launch = a; continue; }
        if (sscanf(line, "segment %x %u %u", &a, &b, &c) == 3) {
            if (image->nsegments == 8) { status = fail(error, error_size, "too many segments", NULL); break; }
            image->segments[image->nsegments].addr = a;
            image->segments[image->nsegments].size = c;
            image->segments[image->nsegments].data = (uint8_t *)(uintptr_t)b;   /* offset for now */
            image->nsegments++;
            continue;
        }
        if (sscanf(line, "zero %x %u", &a, &b) == 2) {
            if (image->nzeros == 8) { status = fail(error, error_size, "too many zero ranges", NULL); break; }
            image->zeros[image->nzeros].addr = a;
            image->zeros[image->nzeros].size = b;
            image->nzeros++;
            continue;
        }
        if (sscanf(line, "kernel %95s %x %x %u %63s", name, &a, &b, &c, kinds) == 5) {
            if (image->nkernels == capacity) {
                capacity = capacity ? 2 * capacity : 8;
                image->kernels = realloc(image->kernels, (size_t)capacity * sizeof *image->kernels);
            }
            simt_kernel_info *k = &image->kernels[image->nkernels++];
            memset(k, 0, sizeof *k);
            snprintf(k->name, sizeof k->name, "%s", name);
            k->entry_1d = a;
            k->entry_nd = b;
            k->nargs = (int)c;
            if (c > SIMT_MAX_ARGS) { status = fail(error, error_size, "kernel has too many arguments", name); break; }
            if (c) snprintf(k->kinds, sizeof k->kinds, "%s", kinds);
            continue;
        }
    }
    fclose(manifest);
    if (!status && version != 1) status = fail(error, error_size, "not a simt-image version 1 manifest", manifest_path);
    if (!status) {
        char path[1300];
        snprintf(path, sizeof path, "%s/%s", image->dir, image_name);
        FILE *bytes = fopen(path, "rb");
        if (!bytes) status = fail(error, error_size, "cannot open image bytes", path);
        for (int i = 0; !status && i < image->nsegments; ++i) {
            long offset = (long)(uintptr_t)image->segments[i].data;
            image->segments[i].data = malloc(image->segments[i].size ? image->segments[i].size : 1);
            if (fseek(bytes, offset, SEEK_SET) ||
                fread(image->segments[i].data, 1, image->segments[i].size, bytes) != image->segments[i].size)
                status = fail(error, error_size, "truncated image", path);
        }
        if (bytes) fclose(bytes);
        /* Segments whose data was never allocated still hold offsets: clear them for free(). */
        if (status) for (int i = 0; i < image->nsegments; ++i) image->segments[i].data = NULL;
    } else {
        for (int i = 0; i < image->nsegments; ++i) image->segments[i].data = NULL;
    }
    if (status) simt_image_free(image);
    return status;
}

void simt_image_free(simt_image *image) {
    for (int i = 0; i < image->nsegments; ++i) free(image->segments[i].data);
    free(image->kernels);
    memset(image, 0, sizeof *image);
}

int simt_image_install(simt_device *device, const simt_image *image) {
    for (int i = 0; i < image->nsegments; ++i)
        if (simt_dev_write(device, image->segments[i].addr, image->segments[i].data, image->segments[i].size)) return -1;
    for (int i = 0; i < image->nzeros; ++i)
        if (simt_dev_fill(device, image->zeros[i].addr, 0, image->zeros[i].size)) return -1;
    return 0;
}
