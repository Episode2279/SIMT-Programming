// matmul.cpp -- an OpenCL host program in C++ (the C API, with a little RAII around it).
//
//     make examples && build/examples/matmul [n] [kernel]
//
// kernel: matmul | matmul_rowwise | matmul_pointers | matmul_unrolled   (examples/opencl/matmul.cl)
#include <CL/cl.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static void check(cl_int code, const char *what) {
    if (code != CL_SUCCESS) throw std::runtime_error(std::string(what) + " failed with " + std::to_string(code));
}

// Owns an OpenCL handle and releases it with the matching clRelease* function.
template <class Handle, cl_int (*Release)(Handle)>
struct Owned {
    Handle handle{};
    Owned() = default;
    explicit Owned(Handle h) : handle(h) {}
    Owned(const Owned &) = delete;
    Owned &operator=(const Owned &) = delete;
    Owned(Owned &&other) noexcept : handle(other.handle) { other.handle = nullptr; }
    ~Owned() { if (handle) Release(handle); }
    operator Handle() const { return handle; }
};
using Context = Owned<cl_context, clReleaseContext>;
using Queue = Owned<cl_command_queue, clReleaseCommandQueue>;
using Buffer = Owned<cl_mem, clReleaseMemObject>;
using Program = Owned<cl_program, clReleaseProgram>;
using Kernel = Owned<cl_kernel, clReleaseKernel>;

int main(int argc, char **argv) try {
    const int n = argc > 1 ? std::atoi(argv[1]) : 32;
    const std::string kernel_name = argc > 2 ? argv[2] : "matmul";
    const std::string source_path = argc > 3 ? argv[3] : "examples/opencl/matmul.cl";

    std::mt19937 generator(1);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> a(n * n), b(n * n), c(n * n), expected(n * n, 0.0f);
    for (auto &value : a) value = uniform(generator);
    for (auto &value : b) value = uniform(generator);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k)
            for (int j = 0; j < n; ++j) expected[i * n + j] += a[i * n + k] * b[k * n + j];

    cl_int err;
    cl_platform_id platform;
    cl_device_id device;
    check(clGetPlatformIDs(1, &platform, nullptr), "clGetPlatformIDs");
    check(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr), "clGetDeviceIDs");
    Context context(clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err));
    check(err, "clCreateContext");
    Queue queue(clCreateCommandQueue(context, device, 0, &err));
    check(err, "clCreateCommandQueue");

    const size_t bytes = sizeof(float) * n * n;
    Buffer a_buffer(clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, a.data(), &err));
    check(err, "clCreateBuffer(a)");
    Buffer b_buffer(clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, b.data(), &err));
    check(err, "clCreateBuffer(b)");
    Buffer c_buffer(clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, nullptr, &err));
    check(err, "clCreateBuffer(c)");

    std::ifstream file(source_path);
    if (!file) throw std::runtime_error("cannot read " + source_path);
    std::stringstream text;
    text << file.rdbuf();
    const std::string source = text.str();
    const char *source_pointer = source.c_str();
    Program program(clCreateProgramWithSource(context, 1, &source_pointer, nullptr, &err));
    check(err, "clCreateProgramWithSource");
    if (clBuildProgram(program, 1, &device, "", nullptr, nullptr) != CL_SUCCESS) {
        size_t size = 0;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size);
        std::string log(size, '\0');
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr);
        throw std::runtime_error("build failed:\n" + log);
    }
    Kernel kernel(clCreateKernel(program, kernel_name.c_str(), &err));
    check(err, "clCreateKernel");

    cl_mem handles[3] = {a_buffer, b_buffer, c_buffer};
    for (cl_uint i = 0; i < 3; ++i) check(clSetKernelArg(kernel, i, sizeof(cl_mem), &handles[i]), "clSetKernelArg");
    const cl_int size_argument = n;
    check(clSetKernelArg(kernel, 3, sizeof size_argument, &size_argument), "clSetKernelArg(n)");

    const size_t global[2] = {size_t(n), size_t(n)};
    check(clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, global, nullptr, 0, nullptr, nullptr), "clEnqueueNDRangeKernel");
    check(clEnqueueReadBuffer(queue, c_buffer, CL_TRUE, 0, bytes, c.data(), 0, nullptr, nullptr), "clEnqueueReadBuffer");

    float worst = 0.0f;
    for (int i = 0; i < n * n; ++i) worst = std::max(worst, std::fabs(c[i] - expected[i]));
    cl_simt_run_info run;
    check(clSimtGetLastRun(queue, &run), "clSimtGetLastRun");
    const double fma = double(n) * n * n;
    std::printf("%s %dx%d: max |error| %.2e, %llu cycles, %.2f cycles per multiply-add, %.2f threads/instruction\n",
                kernel_name.c_str(), n, n, worst, (unsigned long long)run.kernel_cycles, run.kernel_cycles / fma,
                double(run.thread_instructions) / double(run.instructions));
    return worst < 1e-3f ? 0 : 1;
} catch (const std::exception &error) {
    std::cerr << "matmul: " << error.what() << "\n";
    return 1;
}
