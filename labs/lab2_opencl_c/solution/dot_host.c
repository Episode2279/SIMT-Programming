/* lab2, part 2, reference solution: host of the three dot-product kernels.
 *
 *     make -C labs/lab2_opencl_c && labs/lab2_opencl_c/solution/dot_host
 */
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>

#define N 4096
#define CHECK(call) do { cl_int e_ = (call); if (e_ != CL_SUCCESS) { fprintf(stderr, "%s failed: %d\n", #call, e_); exit(1); } } while (0)

static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);
    char *text = calloc(1, (size_t)size + 1);
    if (fread(text, 1, (size_t)size, f) != (size_t)size) { perror(path); exit(1); }
    fclose(f);
    return text;
}

int main(int argc, char **argv) {
    const char *kernel_file = argc > 1 ? argv[1] : "labs/lab2_opencl_c/solution/dot.cl";
    static float x[N], y[N], sums[N];
    float expected = 0.0f;
    for (int i = 0; i < N; ++i) {
        x[i] = (float)(i & 7);
        y[i] = (float)((i >> 3) & 3);
        expected += x[i] * y[i];                     /* small integers: exact in any order */
    }

    cl_int err;
    cl_platform_id platform;
    cl_device_id device;
    CHECK(clGetPlatformIDs(1, &platform, NULL));
    CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL));
    size_t group;                                    /* threads of the device = our work-group size */
    CHECK(clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof group, &group, NULL));
    cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    CHECK(err);
    cl_command_queue queue = clCreateCommandQueue(context, device, 0, &err);
    CHECK(err);
    cl_mem x_buffer = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof x, x, &err);
    CHECK(err);
    cl_mem y_buffer = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof y, y, &err);
    CHECK(err);
    cl_mem sums_buffer = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof sums, NULL, &err);
    CHECK(err);

    char *source = read_file(kernel_file);
    cl_program program = clCreateProgramWithSource(context, 1, (const char **)&source, NULL, &err);
    CHECK(err);
    if (clBuildProgram(program, 1, &device, "", NULL, NULL) != CL_SUCCESS) {
        static char log[16384];
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        fprintf(stderr, "build failed:\n%s\n", log);
        return 1;
    }

    int failures = 0;
    const char *names[3] = {"dot_local", "dot_collective", "dot_strips"};
    for (int variant = 0; variant < 3; ++variant) {
        cl_kernel kernel = clCreateKernel(program, names[variant], &err);
        CHECK(err);
        CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &x_buffer));
        CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &y_buffer));
        CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &sums_buffer));
        size_t global = N, local = group, results = N / group;
        if (variant == 0) {
            /* A __local argument: a size and no pointer.  The runtime allocates it per launch. */
            CHECK(clSetKernelArg(kernel, 3, group * sizeof(float), NULL));
        } else if (variant == 2) {
            cl_int n = N;
            CHECK(clSetKernelArg(kernel, 3, sizeof n, &n));
            global = group;                          /* one strip per hardware thread */
            results = group;
        }
        CHECK(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &global, variant == 2 ? NULL : &local, 0, NULL, NULL));
        CHECK(clEnqueueReadBuffer(queue, sums_buffer, CL_TRUE, 0, results * sizeof(float), sums, 0, NULL, NULL));
        float total = 0.0f;
        for (size_t g = 0; g < results; ++g) total += sums[g];      /* the last step is the host's */
        cl_simt_run_info run;
        CHECK(clSimtGetLastRun(queue, &run));
        printf("%-15s dot = %.1f (expected %.1f), %6llu cycles, %5llu warp instructions\n", names[variant],
               total, expected, (unsigned long long)run.kernel_cycles, (unsigned long long)run.instructions);
        failures += total != expected;
        clReleaseKernel(kernel);
    }
    return failures;
}
