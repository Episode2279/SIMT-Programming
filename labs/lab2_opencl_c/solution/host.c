/* lab2, part 1, reference solution of the host side.
 *
 *     make -C labs/lab2_opencl_c && labs/lab2_opencl_c/solution/host labs/lab2_opencl_c/solution/vadd.cl
 */
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>

#define N 1000          /* deliberately not a multiple of the thread count */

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
    const char *kernel_file = argc > 1 ? argv[1] : "labs/lab2_opencl_c/vadd.cl";
    static float a[N], b[N], c[N];
    for (int i = 0; i < N; ++i) {
        a[i] = (float)i;
        b[i] = 0.5f * (float)i;
    }

    cl_int err;
    cl_platform_id platform;
    cl_device_id device;
    CHECK(clGetPlatformIDs(1, &platform, NULL));
    CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL));
    cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    CHECK(err);
    cl_command_queue queue = clCreateCommandQueue(context, device, 0, &err);
    CHECK(err);

    cl_mem a_buffer = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof a, a, &err);
    CHECK(err);
    cl_mem b_buffer = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof b, b, &err);
    CHECK(err);
    cl_mem c_buffer = clCreateBuffer(context, CL_MEM_WRITE_ONLY, sizeof c, NULL, &err);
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
    cl_kernel kernel = clCreateKernel(program, "vadd", &err);
    CHECK(err);

    CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &a_buffer));
    CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_buffer));
    CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &c_buffer));

    /* N is not a multiple of the thread count: the runtime deals the work-items out to the
     * threads (tid, tid + T, ...), and the last "wave" is simply shorter. */
    size_t global = N;
    CHECK(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &global, NULL, 0, NULL, NULL));
    CHECK(clEnqueueReadBuffer(queue, c_buffer, CL_TRUE, 0, sizeof c, c, 0, NULL, NULL));

    int errors = 0;
    for (int i = 0; i < N; ++i) errors += c[i] != a[i] + b[i];
    cl_simt_run_info run;
    CHECK(clSimtGetLastRun(queue, &run));
    printf("vadd: %d of %d elements wrong; %llu cycles\n", errors, N, (unsigned long long)run.kernel_cycles);
    return errors != 0;
}
