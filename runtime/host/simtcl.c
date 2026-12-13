/* simtcl.c -- a small OpenCL 1.2 runtime ("driver") for the simulated SIMT device.
 *
 * What a real GPU driver does, in miniature:
 *
 *   clCreateBuffer            allocate DEVICE memory (a first-fit allocator over the heap region)
 *   clEnqueueWrite/ReadBuffer copy between host memory and device memory
 *   clBuildProgram            run the compiler at RUN TIME: OpenCL C source -> RISC-V program image
 *                             (toolchain/simtcc; results are cached under build/<config>/programs)
 *   clSetKernelArg            marshal arguments: one 32-bit word each (address, integer, float bits)
 *   clEnqueueNDRangeKernel    load the program image, write the launch descriptor, start the
 *                             device (reset) and wait until it reports completion (tohost)
 *
 * Everything executes synchronously: when clEnqueueNDRangeKernel returns, the kernel has run.
 * The device is the Verilator model of the RTL (device/simt_device.cpp), so "time" is clock
 * cycles; profiling info reports cycles x SIMT_CLOCK_NS as nanoseconds.
 */
#include <CL/cl.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "simt_device.h"
#include "simt_image.h"
#include "simt_launch.h"

#ifndef SIMT_HOME_DEFAULT
#define SIMT_HOME_DEFAULT "."
#endif
#define SIMT_CLOCK_NS 2            /* the upstream timing target of the core: a 2 ns clock */
#define HEAP_ALIGN 64u             /* buffers start on a memory-line boundary */

/* ---- objects ---------------------------------------------------------------------------------- */

struct _cl_platform_id { int unused; };
struct _cl_device_id { int unused; };
static struct _cl_platform_id the_platform;
static struct _cl_device_id the_device;

typedef struct heap_block {
    uint32_t addr, size;
    int used;
    struct heap_block *next;
} heap_block;

struct _cl_context {
    int refs;
    simt_device *device;
    heap_block *heap;
    cl_program loaded;              /* program image currently in device memory */
    cl_ulong device_cycles;         /* simulated time so far */
    simt_result last;
    /* launch options */
    cl_uint threads;
    cl_uint schedule;
    cl_ulong max_cycles;
    int verbose;
    char trace[512], issue_log[512];
};

struct _cl_command_queue {
    int refs;
    cl_context context;
    cl_command_queue_properties properties;
};

struct _cl_mem {
    int refs;
    cl_context context;
    uint32_t addr;
    size_t size;
    cl_mem_flags flags;
};

struct _cl_program {
    int refs;
    cl_context context;
    char *source, *log, *options;
    int built;
    simt_image image;
};

struct _cl_kernel {
    int refs;
    cl_program program;
    const simt_kernel_info *info;
    uint32_t words[SIMT_MAX_ARGS];
    uint32_t local_bytes[SIMT_MAX_ARGS];   /* __local arguments: size to allocate per launch */
    unsigned char is_set[SIMT_MAX_ARGS];
};

struct _cl_event {
    int refs;
    cl_ulong start_ns, end_ns;
};

#define SET_ERR(code) do { if (errcode_ret) *errcode_ret = (code); } while (0)

static cl_int info_bytes(const void *src, size_t n, size_t size, void *value, size_t *size_ret) {
    if (size_ret) *size_ret = n;
    if (value) {
        if (size < n) return CL_INVALID_VALUE;
        memcpy(value, src, n);
    }
    return CL_SUCCESS;
}
static cl_int info_string(const char *text, size_t size, void *value, size_t *size_ret) {
    return info_bytes(text, strlen(text) + 1, size, value, size_ret);
}

/* ---- device memory allocator --------------------------------------------------------------------
 * A list of blocks ordered by address; allocate first fit, merge neighbours on free. */

static uint32_t heap_alloc(cl_context context, size_t size) {
    uint32_t need = (uint32_t)((size + HEAP_ALIGN - 1) & ~(size_t)(HEAP_ALIGN - 1));
    if (!need) need = HEAP_ALIGN;
    for (heap_block *b = context->heap; b; b = b->next) {
        if (b->used || b->size < need) continue;
        if (b->size > need) {
            heap_block *rest = malloc(sizeof *rest);
            rest->addr = b->addr + need;
            rest->size = b->size - need;
            rest->used = 0;
            rest->next = b->next;
            b->next = rest;
            b->size = need;
        }
        b->used = 1;
        return b->addr;
    }
    return 0;
}

static void heap_free(cl_context context, uint32_t addr) {
    for (heap_block *b = context->heap; b; b = b->next)
        if (b->addr == addr) b->used = 0;
    for (heap_block *b = context->heap; b && b->next;) {
        if (!b->used && !b->next->used) {
            heap_block *gone = b->next;
            b->size += gone->size;
            b->next = gone->next;
            free(gone);
        } else {
            b = b->next;
        }
    }
}

/* ---- platform and device ---------------------------------------------------------------------- */

cl_int clGetPlatformIDs(cl_uint num_entries, cl_platform_id *platforms, cl_uint *num_platforms) {
    if (num_platforms) *num_platforms = 1;
    if (platforms && num_entries) platforms[0] = &the_platform;
    return CL_SUCCESS;
}

cl_int clGetPlatformInfo(cl_platform_id platform, cl_platform_info name, size_t size, void *value, size_t *size_ret) {
    (void)platform;
    switch (name) {
    case CL_PLATFORM_PROFILE: return info_string("EMBEDDED_PROFILE", size, value, size_ret);
    case CL_PLATFORM_VERSION: return info_string("OpenCL 1.2 SIMT-Programming (subset)", size, value, size_ret);
    case CL_PLATFORM_NAME: return info_string("SIMT Lab", size, value, size_ret);
    case CL_PLATFORM_VENDOR: return info_string("SIMT-Programming teaching project", size, value, size_ret);
    case CL_PLATFORM_EXTENSIONS: return info_string("", size, value, size_ret);
    default: return CL_INVALID_VALUE;
    }
}

cl_int clGetDeviceIDs(cl_platform_id platform, cl_device_type type, cl_uint num_entries, cl_device_id *devices,
                      cl_uint *num_devices) {
    (void)platform;
    if (!(type & (CL_DEVICE_TYPE_DEFAULT | CL_DEVICE_TYPE_GPU))) {
        if (num_devices) *num_devices = 0;
        return CL_DEVICE_NOT_FOUND;
    }
    if (num_devices) *num_devices = 1;
    if (devices && num_entries) devices[0] = &the_device;
    return CL_SUCCESS;
}

cl_int clGetDeviceInfo(cl_device_id device, cl_device_info name, size_t size, void *value, size_t *size_ret) {
    const simt_info *info = simt_dev_info();
    if (device != &the_device) return CL_INVALID_DEVICE;
    char text[256];
    switch (name) {
    case CL_DEVICE_TYPE: { cl_device_type v = CL_DEVICE_TYPE_GPU; return info_bytes(&v, sizeof v, size, value, size_ret); }
    case CL_DEVICE_VENDOR_ID: { cl_uint v = 0x51d7; return info_bytes(&v, sizeof v, size, value, size_ret); }
    case CL_DEVICE_MAX_COMPUTE_UNITS: { cl_uint v = info->lanes; return info_bytes(&v, sizeof v, size, value, size_ret); }
    case CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS: { cl_uint v = 3; return info_bytes(&v, sizeof v, size, value, size_ret); }
    case CL_DEVICE_MAX_WORK_GROUP_SIZE: { size_t v = info->threads; return info_bytes(&v, sizeof v, size, value, size_ret); }
    case CL_DEVICE_MAX_WORK_ITEM_SIZES: { size_t v[3] = {info->threads, 1, 1}; return info_bytes(v, sizeof v, size, value, size_ret); }
    case CL_DEVICE_MAX_MEM_ALLOC_SIZE:
    case CL_DEVICE_GLOBAL_MEM_SIZE: { cl_ulong v = info->heap_end - info->heap_start; return info_bytes(&v, sizeof v, size, value, size_ret); }
    case CL_DEVICE_NAME:
        snprintf(text, sizeof text, "SIMT core %s (RTL simulation): %u lanes, %u threads, %u per warp", info->config,
                 info->lanes, info->threads, info->threads_per_warp);
        return info_string(text, size, value, size_ret);
    case CL_DEVICE_VENDOR: return info_string("SIMT-Programming teaching project", size, value, size_ret);
    case CL_DRIVER_VERSION: return info_string("simtcl 1.0", size, value, size_ret);
    case CL_DEVICE_PROFILE: return info_string("EMBEDDED_PROFILE", size, value, size_ret);
    case CL_DEVICE_VERSION: return info_string("OpenCL 1.2 SIMT-Programming (subset)", size, value, size_ret);
    case CL_DEVICE_EXTENSIONS: return info_string("", size, value, size_ret);
    case CL_DEVICE_PLATFORM: { cl_platform_id v = &the_platform; return info_bytes(&v, sizeof v, size, value, size_ret); }
    default: return CL_INVALID_VALUE;
    }
}

/* ---- context ------------------------------------------------------------------------------------ */

static cl_int set_option(cl_context context, const char *name, const char *value) {
    const simt_info *info = simt_dev_info();
    if (!strcmp(name, "threads")) {
        unsigned long n = strtoul(value, NULL, 0);
        if (!n || n > info->threads || (n & (n - 1))) return CL_INVALID_VALUE;
        context->threads = (cl_uint)n;
    } else if (!strcmp(name, "schedule")) {
        if (!strcmp(value, "stride")) context->schedule = SIMT_SCHEDULE_STRIDE;
        else if (!strcmp(value, "block")) context->schedule = SIMT_SCHEDULE_BLOCK;
        else return CL_INVALID_VALUE;
    } else if (!strcmp(name, "max_cycles")) {
        context->max_cycles = strtoull(value, NULL, 0);
    } else if (!strcmp(name, "verbose")) {
        context->verbose = atoi(value);
    } else if (!strcmp(name, "trace")) {
        snprintf(context->trace, sizeof context->trace, "%s", value);
    } else if (!strcmp(name, "issue_log")) {
        snprintf(context->issue_log, sizeof context->issue_log, "%s", value);
    } else {
        return CL_INVALID_VALUE;
    }
    return CL_SUCCESS;
}

cl_context clCreateContext(const cl_context_properties *properties, cl_uint num_devices, const cl_device_id *devices,
                           void (*notify)(const char *, const void *, size_t, void *), void *user_data,
                           cl_int *errcode_ret) {
    (void)properties; (void)notify; (void)user_data;
    if (num_devices != 1 || !devices || devices[0] != &the_device) { SET_ERR(CL_INVALID_DEVICE); return NULL; }
    const simt_info *info = simt_dev_info();
    cl_context context = calloc(1, sizeof *context);
    context->refs = 1;
    context->device = simt_dev_open();
    context->heap = calloc(1, sizeof *context->heap);
    context->heap->addr = info->heap_start;
    context->heap->size = info->heap_end - info->heap_start;
    context->threads = info->threads;
    context->schedule = SIMT_SCHEDULE_STRIDE;
    static const char *const names[] = {"threads", "schedule", "max_cycles", "verbose", "trace", "issue_log"};
    static const char *const envs[] = {"SIMT_THREADS", "SIMT_SCHEDULE", "SIMT_MAX_CYCLES", "SIMT_VERBOSE", "SIMT_TRACE",
                                       "SIMT_ISSUE_LOG"};
    for (int i = 0; i < 6; ++i) {
        const char *value = getenv(envs[i]);
        if (value && *value && set_option(context, names[i], value))
            fprintf(stderr, "simtcl: ignoring invalid %s=%s\n", envs[i], value);
    }
    SET_ERR(CL_SUCCESS);
    return context;
}

cl_int clRetainContext(cl_context context) {
    if (!context) return CL_INVALID_CONTEXT;
    context->refs++;
    return CL_SUCCESS;
}

cl_int clReleaseContext(cl_context context) {
    if (!context) return CL_INVALID_CONTEXT;
    if (--context->refs) return CL_SUCCESS;
    simt_dev_close(context->device);
    for (heap_block *b = context->heap; b;) {
        heap_block *next = b->next;
        free(b);
        b = next;
    }
    free(context);
    return CL_SUCCESS;
}

/* ---- command queue ------------------------------------------------------------------------------ */

cl_command_queue clCreateCommandQueue(cl_context context, cl_device_id device, cl_command_queue_properties properties,
                                      cl_int *errcode_ret) {
    if (!context) { SET_ERR(CL_INVALID_CONTEXT); return NULL; }
    if (device != &the_device) { SET_ERR(CL_INVALID_DEVICE); return NULL; }
    cl_command_queue queue = calloc(1, sizeof *queue);
    queue->refs = 1;
    queue->context = context;
    queue->properties = properties;
    context->refs++;
    SET_ERR(CL_SUCCESS);
    return queue;
}
cl_int clRetainCommandQueue(cl_command_queue queue) {
    if (!queue) return CL_INVALID_COMMAND_QUEUE;
    queue->refs++;
    return CL_SUCCESS;
}
cl_int clReleaseCommandQueue(cl_command_queue queue) {
    if (!queue) return CL_INVALID_COMMAND_QUEUE;
    if (--queue->refs) return CL_SUCCESS;
    clReleaseContext(queue->context);
    free(queue);
    return CL_SUCCESS;
}
cl_int clFlush(cl_command_queue queue) { return queue ? CL_SUCCESS : CL_INVALID_COMMAND_QUEUE; }
cl_int clFinish(cl_command_queue queue) { return queue ? CL_SUCCESS : CL_INVALID_COMMAND_QUEUE; }

/* ---- events: every command has already completed when its event is returned ------------------- */

static void make_event(cl_event *event, cl_ulong start_cycles, cl_ulong end_cycles) {
    if (!event) return;
    *event = calloc(1, sizeof **event);
    (*event)->refs = 1;
    (*event)->start_ns = start_cycles * SIMT_CLOCK_NS;
    (*event)->end_ns = end_cycles * SIMT_CLOCK_NS;
}
cl_int clWaitForEvents(cl_uint num_events, const cl_event *event_list) {
    return (num_events && event_list) ? CL_SUCCESS : CL_INVALID_VALUE;
}
cl_int clGetEventProfilingInfo(cl_event event, cl_profiling_info name, size_t size, void *value, size_t *size_ret) {
    if (!event) return CL_INVALID_EVENT;
    switch (name) {
    case CL_PROFILING_COMMAND_QUEUED:
    case CL_PROFILING_COMMAND_SUBMIT:
    case CL_PROFILING_COMMAND_START: return info_bytes(&event->start_ns, sizeof(cl_ulong), size, value, size_ret);
    case CL_PROFILING_COMMAND_END: return info_bytes(&event->end_ns, sizeof(cl_ulong), size, value, size_ret);
    default: return CL_INVALID_VALUE;
    }
}
cl_int clRetainEvent(cl_event event) {
    if (!event) return CL_INVALID_EVENT;
    event->refs++;
    return CL_SUCCESS;
}
cl_int clReleaseEvent(cl_event event) {
    if (!event) return CL_INVALID_EVENT;
    if (!--event->refs) free(event);
    return CL_SUCCESS;
}

/* ---- buffers ------------------------------------------------------------------------------------ */

cl_mem clCreateBuffer(cl_context context, cl_mem_flags flags, size_t size, void *host_ptr, cl_int *errcode_ret) {
    if (!context) { SET_ERR(CL_INVALID_CONTEXT); return NULL; }
    if (!size) { SET_ERR(CL_INVALID_BUFFER_SIZE); return NULL; }
    const int wants_host = (flags & (CL_MEM_COPY_HOST_PTR | CL_MEM_USE_HOST_PTR)) != 0;
    if (wants_host != (host_ptr != NULL)) { SET_ERR(CL_INVALID_HOST_PTR); return NULL; }
    uint32_t addr = heap_alloc(context, size);
    if (!addr) { SET_ERR(CL_MEM_OBJECT_ALLOCATION_FAILURE); return NULL; }
    cl_mem mem = calloc(1, sizeof *mem);
    mem->refs = 1;
    mem->context = context;
    mem->addr = addr;
    mem->size = size;
    mem->flags = flags;
    context->refs++;
    /* The device has its own memory: USE_HOST_PTR is served as a copy at creation (read the
     * results back with clEnqueueReadBuffer). */
    if (host_ptr) simt_dev_write(context->device, addr, host_ptr, (uint32_t)size);
    else simt_dev_fill(context->device, addr, 0, (uint32_t)size);
    SET_ERR(CL_SUCCESS);
    return mem;
}

cl_int clRetainMemObject(cl_mem mem) {
    if (!mem) return CL_INVALID_MEM_OBJECT;
    mem->refs++;
    return CL_SUCCESS;
}

cl_int clReleaseMemObject(cl_mem mem) {
    if (!mem) return CL_INVALID_MEM_OBJECT;
    if (--mem->refs) return CL_SUCCESS;
    heap_free(mem->context, mem->addr);
    clReleaseContext(mem->context);
    free(mem);
    return CL_SUCCESS;
}

cl_int clEnqueueReadBuffer(cl_command_queue queue, cl_mem buffer, cl_bool blocking, size_t offset, size_t size, void *ptr,
                           cl_uint num_wait, const cl_event *wait_list, cl_event *event) {
    (void)blocking; (void)num_wait; (void)wait_list;
    if (!queue) return CL_INVALID_COMMAND_QUEUE;
    if (!buffer || buffer->context != queue->context) return CL_INVALID_MEM_OBJECT;
    if (!ptr || offset + size > buffer->size) return CL_INVALID_VALUE;
    simt_dev_read(queue->context->device, buffer->addr + (uint32_t)offset, ptr, (uint32_t)size);
    make_event(event, queue->context->device_cycles, queue->context->device_cycles);
    return CL_SUCCESS;
}

cl_int clEnqueueWriteBuffer(cl_command_queue queue, cl_mem buffer, cl_bool blocking, size_t offset, size_t size,
                            const void *ptr, cl_uint num_wait, const cl_event *wait_list, cl_event *event) {
    (void)blocking; (void)num_wait; (void)wait_list;
    if (!queue) return CL_INVALID_COMMAND_QUEUE;
    if (!buffer || buffer->context != queue->context) return CL_INVALID_MEM_OBJECT;
    if (!ptr || offset + size > buffer->size) return CL_INVALID_VALUE;
    simt_dev_write(queue->context->device, buffer->addr + (uint32_t)offset, ptr, (uint32_t)size);
    make_event(event, queue->context->device_cycles, queue->context->device_cycles);
    return CL_SUCCESS;
}

cl_int clEnqueueCopyBuffer(cl_command_queue queue, cl_mem src, cl_mem dst, size_t src_offset, size_t dst_offset,
                           size_t size, cl_uint num_wait, const cl_event *wait_list, cl_event *event) {
    (void)num_wait; (void)wait_list;
    if (!queue) return CL_INVALID_COMMAND_QUEUE;
    if (!src || !dst || src->context != queue->context || dst->context != queue->context) return CL_INVALID_MEM_OBJECT;
    if (src_offset + size > src->size || dst_offset + size > dst->size) return CL_INVALID_VALUE;
    void *bytes = malloc(size ? size : 1);
    simt_dev_read(queue->context->device, src->addr + (uint32_t)src_offset, bytes, (uint32_t)size);
    simt_dev_write(queue->context->device, dst->addr + (uint32_t)dst_offset, bytes, (uint32_t)size);
    free(bytes);
    make_event(event, queue->context->device_cycles, queue->context->device_cycles);
    return CL_SUCCESS;
}

/* ---- programs: the run-time compiler -------------------------------------------------------------- */

static char *copy_string(const char *text) {
    char *copy = malloc(strlen(text) + 1);
    strcpy(copy, text);
    return copy;
}

cl_program clCreateProgramWithSource(cl_context context, cl_uint count, const char **strings, const size_t *lengths,
                                     cl_int *errcode_ret) {
    if (!context) { SET_ERR(CL_INVALID_CONTEXT); return NULL; }
    if (!count || !strings) { SET_ERR(CL_INVALID_VALUE); return NULL; }
    size_t total = 0;
    for (cl_uint i = 0; i < count; ++i) {
        if (!strings[i]) { SET_ERR(CL_INVALID_VALUE); return NULL; }
        total += (lengths && lengths[i]) ? lengths[i] : strlen(strings[i]);
    }
    cl_program program = calloc(1, sizeof *program);
    program->refs = 1;
    program->context = context;
    program->source = malloc(total + 2);
    size_t at = 0;
    for (cl_uint i = 0; i < count; ++i) {
        size_t n = (lengths && lengths[i]) ? lengths[i] : strlen(strings[i]);
        memcpy(program->source + at, strings[i], n);
        at += n;
    }
    program->source[at++] = '\n';
    program->source[at] = 0;
    program->log = copy_string("");
    program->options = copy_string("");
    context->refs++;
    SET_ERR(CL_SUCCESS);
    return program;
}

static void append(char **text, size_t *length, const char *more) {
    size_t n = strlen(more);
    *text = realloc(*text, *length + n + 1);
    memcpy(*text + *length, more, n + 1);
    *length += n;
}

cl_int clBuildProgram(cl_program program, cl_uint num_devices, const cl_device_id *device_list, const char *options,
                      void (*notify)(cl_program, void *), void *user_data) {
    (void)num_devices; (void)device_list;
    if (!program) return CL_INVALID_PROGRAM;
    const simt_info *info = simt_dev_info();
    const char *home = getenv("SIMT_HOME");
    const char *python = getenv("SIMT_PYTHON");
    if (!home || !*home) home = SIMT_HOME_DEFAULT;
    if (!python || !*python) python = "python3";
    if (program->built) { simt_image_free(&program->image); program->built = 0; }
    if (program->context->loaded == program) program->context->loaded = NULL;
    free(program->options);
    program->options = copy_string(options ? options : "");

    /* Hand the source and the options to the compiler driver through files (no shell quoting). */
    static unsigned counter;
    char stem[1200], path[1300], command[4096], manifest[2048] = "";
    snprintf(stem, sizeof stem, "%s/build/%s/programs", home, info->config);
    snprintf(command, sizeof command, "mkdir -p '%s'", stem);
    if (system(command)) return CL_OUT_OF_RESOURCES;
    snprintf(stem, sizeof stem, "%s/build/%s/programs/incoming-%ld-%u", home, info->config, (long)getpid(), counter++);
    snprintf(path, sizeof path, "%s.cl", stem);
    FILE *file = fopen(path, "w");
    if (!file) return CL_OUT_OF_RESOURCES;
    fputs(program->source, file);
    fclose(file);
    snprintf(path, sizeof path, "%s.opts", stem);
    file = fopen(path, "w");
    if (!file) return CL_OUT_OF_RESOURCES;
    fputs(program->options, file);
    fclose(file);

    snprintf(command, sizeof command, "'%s' '%s/toolchain/simtcc' --config '%s' --mode cl --from-runtime '%s.cl' 2>&1",
             python, home, info->config_path, stem);
    FILE *pipe = popen(command, "r");
    if (!pipe) return CL_COMPILER_NOT_AVAILABLE;
    char *log = copy_string("");
    size_t log_length = 0;
    char line[2048];
    while (fgets(line, sizeof line, pipe)) {
        if (!strncmp(line, "SIMT-MANIFEST: ", 15)) {
            snprintf(manifest, sizeof manifest, "%s", line + 15);
            manifest[strcspn(manifest, "\r\n")] = 0;
        } else {
            append(&log, &log_length, line);
        }
    }
    int status = pclose(pipe);
    free(program->log);
    program->log = log;
    if (status || !manifest[0]) return CL_BUILD_PROGRAM_FAILURE;
    char error[512];
    if (simt_image_load(manifest, &program->image, error, sizeof error)) {
        append(&program->log, &log_length, error);
        return CL_BUILD_PROGRAM_FAILURE;
    }
    program->built = 1;
    if (notify) notify(program, user_data);
    return CL_SUCCESS;
}

cl_int clGetProgramBuildInfo(cl_program program, cl_device_id device, cl_program_build_info name, size_t size,
                             void *value, size_t *size_ret) {
    (void)device;
    if (!program) return CL_INVALID_PROGRAM;
    switch (name) {
    case CL_PROGRAM_BUILD_STATUS: {
        cl_build_status v = program->built ? CL_BUILD_SUCCESS : (program->log[0] ? CL_BUILD_ERROR : CL_BUILD_NONE);
        return info_bytes(&v, sizeof v, size, value, size_ret);
    }
    case CL_PROGRAM_BUILD_OPTIONS: return info_string(program->options, size, value, size_ret);
    case CL_PROGRAM_BUILD_LOG: return info_string(program->log, size, value, size_ret);
    default: return CL_INVALID_VALUE;
    }
}

cl_int clRetainProgram(cl_program program) {
    if (!program) return CL_INVALID_PROGRAM;
    program->refs++;
    return CL_SUCCESS;
}

cl_int clReleaseProgram(cl_program program) {
    if (!program) return CL_INVALID_PROGRAM;
    if (--program->refs) return CL_SUCCESS;
    if (program->context->loaded == program) program->context->loaded = NULL;
    if (program->built) simt_image_free(&program->image);
    free(program->source);
    free(program->log);
    free(program->options);
    clReleaseContext(program->context);
    free(program);
    return CL_SUCCESS;
}

const char *clSimtGetProgramDir(cl_program program) { return (program && program->built) ? program->image.dir : ""; }

/* ---- kernels ------------------------------------------------------------------------------------ */

cl_kernel clCreateKernel(cl_program program, const char *name, cl_int *errcode_ret) {
    if (!program) { SET_ERR(CL_INVALID_PROGRAM); return NULL; }
    if (!program->built) { SET_ERR(CL_INVALID_PROGRAM_EXECUTABLE); return NULL; }
    if (!name) { SET_ERR(CL_INVALID_VALUE); return NULL; }
    for (int i = 0; i < program->image.nkernels; ++i) {
        if (strcmp(program->image.kernels[i].name, name)) continue;
        cl_kernel kernel = calloc(1, sizeof *kernel);
        kernel->refs = 1;
        kernel->program = program;
        kernel->info = &program->image.kernels[i];
        program->refs++;
        SET_ERR(CL_SUCCESS);
        return kernel;
    }
    SET_ERR(CL_INVALID_KERNEL_NAME);
    return NULL;
}

cl_int clGetKernelInfo(cl_kernel kernel, cl_kernel_info name, size_t size, void *value, size_t *size_ret) {
    if (!kernel) return CL_INVALID_KERNEL;
    switch (name) {
    case CL_KERNEL_FUNCTION_NAME: return info_string(kernel->info->name, size, value, size_ret);
    case CL_KERNEL_NUM_ARGS: { cl_uint v = (cl_uint)kernel->info->nargs; return info_bytes(&v, sizeof v, size, value, size_ret); }
    default: return CL_INVALID_VALUE;
    }
}

/* One 32-bit word per argument.  A buffer becomes its device address; a scalar is copied
 * bit for bit; a NULL pointer with a size asks for __local memory, allocated at launch. */
cl_int clSetKernelArg(cl_kernel kernel, cl_uint index, size_t size, const void *value) {
    if (!kernel) return CL_INVALID_KERNEL;
    if (index >= (cl_uint)kernel->info->nargs) return CL_INVALID_ARG_INDEX;
    const char kind = kernel->info->kinds[index];
    kernel->local_bytes[index] = 0;
    if (kind == 'p') {
        if (!value) {
            if (!size) return CL_INVALID_ARG_SIZE;
            kernel->local_bytes[index] = (uint32_t)size;
            kernel->words[index] = 0;
        } else {
            if (size != sizeof(cl_mem)) return CL_INVALID_ARG_SIZE;
            cl_mem mem = *(const cl_mem *)value;
            if (mem && mem->context != kernel->program->context) return CL_INVALID_MEM_OBJECT;
            kernel->words[index] = mem ? mem->addr : 0;
        }
    } else {
        if (!value) return CL_INVALID_ARG_VALUE;
        if (size != 1 && size != 2 && size != 4) return CL_INVALID_ARG_SIZE;   /* int and float are 4 bytes */
        uint32_t word = 0;
        memcpy(&word, value, size);
        kernel->words[index] = word;
    }
    kernel->is_set[index] = 1;
    return CL_SUCCESS;
}

cl_int clRetainKernel(cl_kernel kernel) {
    if (!kernel) return CL_INVALID_KERNEL;
    kernel->refs++;
    return CL_SUCCESS;
}

cl_int clReleaseKernel(cl_kernel kernel) {
    if (!kernel) return CL_INVALID_KERNEL;
    if (--kernel->refs) return CL_SUCCESS;
    clReleaseProgram(kernel->program);
    free(kernel);
    return CL_SUCCESS;
}

/* ---- launch --------------------------------------------------------------------------------------- */

cl_int clEnqueueNDRangeKernel(cl_command_queue queue, cl_kernel kernel, cl_uint work_dim, const size_t *global_offset,
                              const size_t *global_size, const size_t *local_size, cl_uint num_wait,
                              const cl_event *wait_list, cl_event *event) {
    (void)num_wait; (void)wait_list;
    if (!queue) return CL_INVALID_COMMAND_QUEUE;
    if (!kernel) return CL_INVALID_KERNEL;
    cl_context context = queue->context;
    cl_program program = kernel->program;
    if (program->context != context) return CL_INVALID_CONTEXT;
    if (work_dim < 1 || work_dim > 3) return CL_INVALID_WORK_DIMENSION;
    if (!global_size) return CL_INVALID_GLOBAL_WORK_SIZE;
    for (int i = 0; i < kernel->info->nargs; ++i)
        if (!kernel->is_set[i]) return CL_INVALID_KERNEL_ARGS;

    simt_launch_t launch;
    memset(&launch, 0, sizeof launch);
    cl_ulong total = 1;
    for (cl_uint d = 0; d < 3; ++d) {
        size_t g = d < work_dim ? global_size[d] : 1;
        if (!g || g > 0x7fffffffu) return CL_INVALID_GLOBAL_WORK_SIZE;
        if (d < work_dim && global_offset && global_offset[d]) return CL_INVALID_GLOBAL_OFFSET;
        launch.gsize[d] = (uint32_t)g;
        total *= g;
    }
    if (total > 0x7fffffffu) return CL_INVALID_GLOBAL_WORK_SIZE;
    if (local_size) {
        /* One work-group is one wave of the participating threads. */
        if (local_size[0] != context->threads || global_size[0] % local_size[0]) return CL_INVALID_WORK_GROUP_SIZE;
        for (cl_uint d = 1; d < work_dim; ++d)
            if (local_size[d] != 1) return CL_INVALID_WORK_GROUP_SIZE;
    }
    launch.dim = work_dim;
    launch.total = (uint32_t)total;
    launch.threads = context->threads;
    while ((1u << launch.tshift) < launch.threads) launch.tshift++;
    launch.schedule = context->schedule;
    launch.chunk = (uint32_t)((total + launch.threads - 1) / launch.threads);
    launch.entry = work_dim == 1 ? kernel->info->entry_1d : kernel->info->entry_nd;

    /* __local arguments: scratch memory that lives for this launch only. */
    uint32_t scratch[SIMT_MAX_ARGS] = {0};
    cl_int status = CL_SUCCESS;
    for (int i = 0; i < kernel->info->nargs; ++i) {
        launch.args[i] = kernel->words[i];
        if (kernel->local_bytes[i]) {
            scratch[i] = heap_alloc(context, kernel->local_bytes[i]);
            if (!scratch[i]) status = CL_MEM_OBJECT_ALLOCATION_FAILURE;
            else simt_dev_fill(context->device, scratch[i], 0, kernel->local_bytes[i]);
            launch.args[i] = scratch[i];
        }
    }

    if (status == CL_SUCCESS) {
        /* The program image (code + its static data) goes into device memory when it is not
         * the one loaded last; buffers live in the heap and are untouched. */
        if (context->loaded != program) {
            simt_image_install(context->device, &program->image);
            context->loaded = program;
        }
        simt_dev_write(context->device, program->image.launch, &launch, sizeof launch);
        simt_dev_trace(context->device, context->trace[0] ? context->trace : NULL);
        simt_dev_issue_log(context->device, context->issue_log[0] ? context->issue_log : NULL);

        const cl_ulong before = context->device_cycles;
        int run = simt_dev_run(context->device, context->max_cycles, &context->last);
        context->device_cycles += context->last.cycles;
        const char *console = simt_dev_console(context->device);
        if (*console) { fputs(console, stdout); fflush(stdout); }
        if (run != SIMT_RUN_OK) {
            fprintf(stderr, "simtcl: kernel '%s' did not complete after %llu cycles: %s\n", kernel->info->name,
                    (unsigned long long)context->last.cycles, simt_dev_error(context->device));
            status = CL_OUT_OF_RESOURCES;
        } else if (context->verbose) {
            const simt_result *r = &context->last;
            fprintf(stderr, "[simt] %-16s global=(%u,%u,%u) threads=%u %s: %llu cycles, %llu warp instructions, "
                    "%.2f threads/instruction\n", kernel->info->name, launch.gsize[0], launch.gsize[1], launch.gsize[2],
                    launch.threads, launch.schedule == SIMT_SCHEDULE_BLOCK ? "block" : "stride",
                    (unsigned long long)r->roi_cycles, (unsigned long long)r->instructions,
                    r->instructions ? (double)r->thread_instructions / (double)r->instructions : 0.0);
        }
        make_event(event, before, context->device_cycles);
    }
    for (int i = 0; i < kernel->info->nargs; ++i)
        if (scratch[i]) heap_free(context, scratch[i]);
    return status;
}

/* ---- extensions ----------------------------------------------------------------------------------- */

cl_int clSimtGetLastRun(cl_command_queue queue, cl_simt_run_info *info) {
    if (!queue || !info) return CL_INVALID_VALUE;
    const simt_result *r = &queue->context->last;
    info->status = r->status;
    info->cycles = r->cycles;
    info->kernel_cycles = r->roi_cycles;
    info->instructions = r->instructions;
    info->thread_instructions = r->thread_instructions;
    return CL_SUCCESS;
}
const char *clSimtGetLastStats(cl_command_queue queue) { return queue ? simt_dev_stats_json(queue->context->device) : "{}"; }
const char *clSimtGetLastConsole(cl_command_queue queue) { return queue ? simt_dev_console(queue->context->device) : ""; }
const char *clSimtGetLastError(cl_command_queue queue) { return queue ? simt_dev_error(queue->context->device) : ""; }
cl_int clSimtSetOption(cl_command_queue queue, const char *name, const char *value) {
    if (!queue || !name || !value) return CL_INVALID_VALUE;
    return set_option(queue->context, name, value);
}
cl_uint clSimtGetBufferAddress(cl_mem buffer) { return buffer ? buffer->addr : 0; }
