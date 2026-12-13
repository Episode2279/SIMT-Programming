/* saxpy.c -- an OpenCL host program in C, exactly as it would be written for a real GPU.
 *
 *     make examples            (or see the compile line in docs/quickstart.md)
 *     build/examples/saxpy
 */
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>

#define N 1024

static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);
    char *text = malloc((size_t)size + 1);
    if (fread(text, 1, (size_t)size, f) != (size_t)size) { perror(path); exit(1); }
    text[size] = 0;
    fclose(f);
    return text;
}

#define CHECK(call) do { cl_int e_ = (call); if (e_ != CL_SUCCESS) { fprintf(stderr, "%s failed: %d\n", #call, e_); exit(1); } } while (0)

int main(int argc, char **argv) {
    const char *source_path = argc > 1 ? argv[1] : "examples/opencl/saxpy.cl";
    static float x[N], y[N], expected[N];
    const float a = 2.5f;
    for (int i = 0; i < N; ++i) {
        x[i] = (float)i * 0.5f;
        y[i] = (float)(N - i);
        expected[i] = a * x[i] + y[i];
    }

    cl_int err;
    cl_platform_id platform;
    cl_device_id device;
    CHECK(clGetPlatformIDs(1, &platform, NULL));
    CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL));
    char name[256];
    CHECK(clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof name, name, NULL));
    printf("device: %s\n", name);

    cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    CHECK(err);
    cl_command_queue queue = clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &err);
    CHECK(err);

    /* Buffers live in DEVICE memory; COPY_HOST_PTR uploads the initial contents. */
    cl_mem x_buffer = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof x, x, &err);
    CHECK(err);
    cl_mem y_buffer = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, sizeof y, y, &err);
    CHECK(err);

    /* The kernel is compiled now, at run time, for the device we found. */
    char *source = read_file(source_path);
    cl_program program = clCreateProgramWithSource(context, 1, (const char **)&source, NULL, &err);
    CHECK(err);
    if (clBuildProgram(program, 1, &device, "", NULL, NULL) != CL_SUCCESS) {
        static char log[16384];
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        fprintf(stderr, "build failed:\n%s\n", log);
        return 1;
    }
    cl_kernel kernel = clCreateKernel(program, "saxpy", &err);
    CHECK(err);

    CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &x_buffer));
    CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &y_buffer));
    CHECK(clSetKernelArg(kernel, 2, sizeof(cl_float), &a));

    size_t global = N;
    cl_event done;
    CHECK(clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &global, NULL, 0, NULL, &done));
    CHECK(clEnqueueReadBuffer(queue, y_buffer, CL_TRUE, 0, sizeof y, y, 0, NULL, NULL));

    int errors = 0;
    for (int i = 0; i < N; ++i) errors += y[i] != expected[i];
    cl_ulong start, end;
    CHECK(clGetEventProfilingInfo(done, CL_PROFILING_COMMAND_START, sizeof start, &start, NULL));
    CHECK(clGetEventProfilingInfo(done, CL_PROFILING_COMMAND_END, sizeof end, &end, NULL));
    cl_simt_run_info run;
    CHECK(clSimtGetLastRun(queue, &run));
    printf("saxpy of %d elements: %s\n", N, errors ? "WRONG" : "correct");
    printf("simulated time %llu ns = %llu cycles at 2 ns; %.2f cycles per element\n",
           (unsigned long long)(end - start), (unsigned long long)run.cycles, (double)run.kernel_cycles / N);

    clReleaseEvent(done);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseMemObject(x_buffer);
    clReleaseMemObject(y_buffer);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);
    free(source);
    return errors != 0;
}
