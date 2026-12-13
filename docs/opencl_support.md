# OpenCL 支持范围

本项目实现的是 OpenCL 1.2 的一个**子集**，目标是"能练习 OpenCL 编程模型、能看懂每一层"，不是一致性实现。

## Kernel 语言（OpenCL C）

kernel 文件按 C（`gnu11`）编译，编译前自动包含
[runtime/device/include/simt_cl.h](../runtime/device/include/simt_cl.h)——OpenCL C 相对 C99 多出来的东西
都在这个头文件里，读它就是 lab2 的一部分。

| 类别 | 支持 | 说明 |
| --- | --- | --- |
| 限定符 | `__kernel` `__global` `__local` `__constant` `__private`（及无下划线形式） | 核只有一个地址空间，地址空间限定符只是标注 |
| 标量类型 | `char` `uchar` `short` `ushort` `int` `uint` `float` `bool` `size_t` | `long` 在这里是 32 位；`ulong` 是 64 位但由软件模拟，不能作 kernel 参数 |
| 工作项函数 | `get_global_id` `get_global_size` `get_local_id` `get_local_size` `get_group_id` `get_num_groups` `get_work_dim` `get_global_offset` | `get_global_id` 是读寄存器，不访存；offset 恒为 0 |
| 同步 | `barrier` `mem_fence` | `barrier` 是一条硬件指令：等所有活着的线程到齐 |
| 数学 | `fabs fmin fmax fma mad sqrt rsqrt exp tanh floor ceil trunc step`、`min max clamp`（整数和 float） | 每个都是一两条指令；`exp` 是硬件 exp 单元；没有 `log sin cos pow` |
| 扩展 | `simt_reduce_add` `simt_reduce_max` `simt_user_op` `simt_clamp` `simt_leaky_relu` `simt_sigmoid` `simt_printf` | 硬件归约、用户算子、调试输出 |
| 不支持 | 向量类型（`float4` 等）、image/sampler、`double`、原子操作、`printf("%f")`、kernel 里的结构体按值传参 | 没有 `f` 后缀的浮点常量按单精度处理（与没有 `cl_khr_fp64` 的 OpenCL C 一致） |

kernel 参数只能是：指针（缓冲区或 `__local` 内存）、32 位整数、`float`。每个参数在发射描述符里占一个 32 位字。

编译选项：`clBuildProgram` 的 options 里 `-D` `-I` `-O*` `-f*` `-W*` 原样传给编译器，
`-cl-fast-relaxed-math` 映射为 `-ffast-math`，其它 `-cl-*` 被忽略并在 build log 里说明。
默认 `-O2 -ffp-contract=fast`（`a*b+c` 合成一条 `fmadd.s`，只舍入一次，结果与逐步舍入的 numpy 可能差最后一位；
要逐位对齐就加 `-ffp-contract=off`，见 lab3）。

构建时会做 **ISA 审计**（[python/simtlab/isa.py](../python/simtlab/isa.py)）：链接后的程序里只要有一条核不认识的指令
（整数除法、双精度、压缩指令……）就拒绝生成镜像并指出是哪个函数里的哪条指令。
用到 `/`、`%` 时会链接软件除法并给出提示——核没有除法器。

## 调度：工作项怎样分给硬件线程

设参与的硬件线程数为 T（默认是设备的全部线程，可用 `threads` 选项减少，必须是 2 的幂）。

- `stride`（默认）：线程 t 执行工作项 t, t+T, t+2T, …。相邻线程拿到相邻工作项，
  所以一个 slice 的四条 lane 访问的是同一条存储行。
- `block`：线程 t 执行连续的一段。多核 CPU 运行时常这么做；在 SIMT 上访存不能合并（lab2/lab4 会量出差别）。

2D/3D 的工作项按 x 最快的顺序线性编号后同样分配。一个 work-group 定义为一"波"（T 个线程各执行一个工作项）：
`get_local_id(0)` 是线程号，`get_group_id(0)` 是第几波。所以 `local_work_size` 只能是 `NULL` 或 `(T, 1, 1)`。

kernel 发射器是按 kernel 生成的 C 代码（`build/<配置>/programs/<程序>/…_gen.c`）：
先把参数从发射描述符取到寄存器，再循环执行本线程的工作项，kernel 函数体被内联进循环。

## 主机 API

实现的函数就是 [runtime/host/include/CL/cl.h](../runtime/host/include/CL/cl.h) 里声明的那些（名字、签名、常量值与
Khronos 头文件一致）。行为上的差别：

- 一个平台、一个设备（`CL_DEVICE_TYPE_GPU`）；一切同步执行，event 在返回时已经完成。
- `clGetEventProfilingInfo` 返回的是**仿真时间**：周期数 × 2 ns。
- 缓冲区在设备内存里分配（首次适应，64 字节对齐）。`CL_MEM_USE_HOST_PTR` 按"创建时拷贝一次"处理，
  结果要用 `clEnqueueReadBuffer` 读回。没有 map/unmap、子缓冲区。
- `clBuildProgram` 在运行时调用 `toolchain/simtcc`，按源码和选项的哈希缓存在 `build/<配置>/programs/`。
- kernel 没跑完（超时、全部线程停机、死锁、RTL 断言）时 `clEnqueueNDRangeKernel` 返回
  `CL_OUT_OF_RESOURCES`，并在 stderr 打印每个线程的 PC。
- 扩展 `clSimt*`：取上一次发射的周期数和统计、设置发射选项、查缓冲区的设备地址和程序的构建目录。

发射选项也可以用环境变量给，主机程序不用改：
`SIMT_THREADS=4`、`SIMT_SCHEDULE=block`、`SIMT_VERBOSE=1`（每次发射打印一行）、`SIMT_MAX_CYCLES=…`、
`SIMT_ISSUE_LOG=文件`、`SIMT_TRACE=wave.vcd`（需要 `make device TRACE=1`，C 主机程序要用
`toolchain/simt hostflags --trace` 的链接参数）。
波形文件每个周期约 30 KB（一次 3000 周期的发射就是 90 MB），只在很短的运行上打开。

## Python（`simtlab.cl`）

照 PyOpenCL 的接口：`create_some_context`、`CommandQueue`、`Buffer`、`mem_flags`、`Program(...).build()`、
`prg.kernel_name(queue, global_size, local_size, *args)`、`enqueue_copy`、`LocalMemory`、`Event.profile`。
它是 C 运行时的 ctypes 绑定，没有第二套实现。本项目的扩展：`queue.last_run`、`queue.set_options(...)`、
`Buffer.address`、`Program.build_dir`、`cl.to_device` / `cl.from_device`。
普通 Python 数字会按 kernel 签名自动转成 `int32` / `float32`（PyOpenCL 要求显式写 `np.float32(...)`，
想让脚本可移植就照 PyOpenCL 的写法）。
