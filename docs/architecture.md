# 架构说明：一次 kernel 发射从上到下发生了什么

这份文档按"从硬件往上"的顺序介绍每一层，最后把一次 `prg.saxpy(queue, (1024,), None, x, y, a)` 从 Python
一路追到时钟沿。读的时候建议把对应的源文件开在旁边——每一层都刻意写得很短。

## 1. 硬件：SIMT 核

顶层模块是 `Gpu_partitionedCore`（[rtl/GPU-RTL/GpuPartitionedCore.sv](../rtl/GPU-RTL/GpuPartitionedCore.sv)），
核本身的详细说明在 [rtl/GPU-RTL/README.md](../rtl/GPU-RTL/README.md)。做实验需要的概念只有这几个：

| 名词 | 含义 | 默认配置 p4n16 |
| --- | --- | --- |
| lane | 一条物理执行通路（一个 FMA、一个 ALU……） | 4 |
| partition | 4 条 lane 加上自己的前端和调度 | 1 |
| thread（线程） | 一套寄存器 + 一个 PC，由 `mhartid` 区分 | 16 |
| slice | 同一拍里在 4 条 lane 上一起执行的 4 个线程 | 每个 partition 4 个 |
| warp | 共用一个取指上下文的线程组 = `warp_slices` 个 slice | 2 个 slice = 8 线程 |

要点：

- **线程比 lane 多。** 16 个线程轮流使用 4 条 lane。一条指令对一个 warp 的 8 个线程执行，需要 2 拍（每拍一个 slice）。
- **只有 PC 相同的线程才能一起执行。** 每个线程有自己的 PC。调度器（`Gpu_warpScheduler`）在一个 warp 里挑
  PC 最小的那组线程去取指执行（min-PC 策略），落在别的 PC 上的线程等着。线程因为分支走散叫**发散**，
  重新走到同一个 PC 就自动合并，没有专门的重汇合栈。发散的代价就是同样的指令要发射多次（lab1）。
- **访存按"行"合并。** 一条 load/store 指令的 4 个 lane 地址如果落在同一条存储行里（行宽 = 4 字节 × lane 数：p4 是 16 字节，p8 是 32 字节），
  只需要一次主存事务（`Common_lsuCoalescer`）。相邻线程访问相邻的 `float` 正好是这种情况（lab2、lab4）。
- **指令集** RV32I + Zmmul（有乘法、没有除法）+ F（单精度，含 FMA），加几条自定义指令：

  | 指令 | 编码 | C 里的名字 |
  | --- | --- | --- |
  | barrier：等所有活着的线程到齐 | custom-0 `0x0b` | `simt_barrier()` |
  | exp：每条 lane 一个 6 级流水的 e^x | OP-FP funct7 `0x7a` | `simt_exp(x)` |
  | 归约求和 / 求最大：所有活线程各出一个值，硬件加法树，结果广播给每个线程 | OP-FP funct7 `0x7b` / `0x7c` | `simt_reduce_add(x)` / `simt_reduce_max(x)` |
  | 用户算子（本项目新增） | custom-2 `0x5b`，R4 格式 | `simt_user_op(slot, a, b, c)` |

  不认识的指令、非对齐访存会让执行它的线程**停机**（halt）。`ebreak` 也是停机——固件就用它结束一个线程。
- **主存**只有一个、一个地址空间：代码从 0 开始，数据区从 `DATA_BASE` 开始。核通过一个取指端口和一个
  数据端口访问它；存储阵列本身在 harness 里（C++ 数组）。往 `tohost` 地址写一个字表示程序结束，这个地址由 RTL 识别。

## 2. 设备：把 RTL 包成一个可以调用的东西

[device/simt_device.cpp](../device/simt_device.cpp) + [simt_device.h](../device/simt_device.h)。
Verilator 把 RTL 编译成一个 C++ 类；这层给它配上主存数组和一个时钟循环，对外只有几个 C 函数：
读写设备内存、`simt_dev_run()`（复位，跑到结束，返回周期数）、取统计/控制台输出/错误描述。

- `tick()` 是一个时钟周期：时钟沿之前采样地址，时钟沿之后送回读数据，和同步 RAM 一样。
- harness 额外提供几个内存映射字（地址见 `make info`）：UART（写一个字符）、ROI 标记、周期计数器。
- 每次 `simt_dev_run()` 都新建一个模型：同一个程序永远得到相同的周期数。
- 跑不完的情况都有诊断：超时、所有线程停机、长时间没有指令发射（死锁）、RTL 断言（`$fatal` 被转成 C++ 异常，
  不会把 Python 解释器一起带走），并列出每个线程的 PC。
- 统计来自顶层的调试端口：每发射一条 warp 级指令就能看到 warp、PC 和执行它的线程掩码。

内存布局（p4n16；`python/simtlab/config.py` 是唯一的定义处，链接脚本和 harness 都由它生成）：

```text
0x000000 ─ 0x100000   代码和只读数据（所有线程从 0 开始取指）
0x100000 ─ 0x10ffc0   系统数据：发射描述符、OpenCL 程序镜像的 .data/.bss
0x10ffc0 ─ 0x110000   内存映射字：mark、cycle、uart、tohost
0x110000 ─ 0x1fc000   堆：OpenCL 缓冲区（主机管理）；裸机程序的 .data/.bss
0x1fc000 ─ 0x200000   栈：每个线程 1 KiB，线程 t 的栈顶是 0x200000 - t*1024
```

## 3. 固件：跑在核上的那一点点代码

[runtime/device/](../runtime/device/)。没有操作系统，所以"线程"不是软件创建的，是硬件本来就有的。

- [crt0.S](../runtime/device/crt0.S)（约 30 行）：复位后所有线程从这里开始。按 `mhartid` 分栈，
  调用 `__simt_start(tid)`；返回后，非 0 号线程 `ebreak` 停机，0 号线程执行一次 barrier
  （等其它线程全部停机），然后把返回值写到 `tohost`。
- 裸机程序：`__simt_start` 就是你的 `main`。[include/simt.h](../runtime/device/include/simt.h) 是这一层的全部接口。
- OpenCL 程序：`__simt_start` 在 [simt_rt_cl.c](../runtime/device/simt_rt_cl.c)（不到 20 行）里，
  它读发射描述符，跳到被选中 kernel 的发射器。
- [include/simt_cl.h](../runtime/device/include/simt_cl.h)：OpenCL C 比 C 多出来的全部东西。
  值得注意的一处：工作项的 global id 放在三个被保留的寄存器里（编译选项 `-ffixed-s9/s10/s11`），
  所以 `get_global_id()` 不访存。
- 没有 libc，只有 [simt_libc.c](../runtime/device/simt_libc.c)：`memcpy` 等和一个迷你 `printf`。

## 4. 编译驱动：simtcc

[python/simtlab/build.py](../python/simtlab/build.py)，命令行入口 `toolchain/simtcc`。输入 `.cl` 或 `.c/.S`，输出一个
**程序镜像**（`.simt` 清单 + `.img` 字节）。对 OpenCL 程序：

1. 预处理后用正则找出所有 `__kernel` 函数和它们的参数类型（指针 / 32 位整数 / float）；
2. 生成 `<程序>_gen.c`：`#include` 你的源码，后面跟每个 kernel 的两个**发射器**（1 维快速路径、N 维）；
3. 用 `riscv64-unknown-elf-gcc -march=rv32if_zicsr_zmmul -mabi=ilp32f` 编译、与固件链接；
4. **ISA 审计**（[isa.py](../python/simtlab/isa.py)）：反汇编全部指令，逐条对照核的译码器；
5. 写清单：各段装到哪个地址、发射描述符的地址、每个 kernel 的入口和参数类型串（如 `ppf`）。

每个程序的构建目录里留着 ELF、带源码的反汇编（`.dis`）、链接 map 和生成的发射器，想看随时能看
（Python：`prg.build_dir`）。

## 5. 主机运行时：一个迷你 OpenCL 驱动

[runtime/host/simtcl.c](../runtime/host/simtcl.c)，接口 [CL/cl.h](../runtime/host/include/CL/cl.h)。
它和设备模型链接成一个库 `build/<配置>/libsimtcl.so`；C/C++ 主机程序直接链接它，Python 用 ctypes 调它。

| OpenCL 调用 | 这里做的事 |
| --- | --- |
| `clCreateBuffer` | 在设备堆里分配（首次适应），需要时把主机数据拷进去 |
| `clBuildProgram` | 把源码交给 `simtcc`（真的在运行时启动编译器），加载生成的镜像 |
| `clSetKernelArg` | 按参数类型把值变成一个 32 位字：缓冲区 → 设备地址，标量 → 原样的位 |
| `clEnqueueNDRangeKernel` | 见下一节 |
| `clEnqueueReadBuffer` | 从设备内存拷回主机 |

主机和设备之间的全部约定是一个结构体：发射描述符
[simt_launch.h](../runtime/device/include/simt_launch.h)（入口地址、维数、全局尺寸、参与线程数、调度方式、参数字）。

## 6. 一次发射的全过程

`prg.saxpy(queue, (1024,), None, x_buf, y_buf, np.float32(2.5))`：

1. **Python**（`simtlab/cl.py`）：三次 `clSetKernelArg`，一次 `clEnqueueNDRangeKernel`。
2. **驱动**（`simtcl.c`）：如果设备内存里装的不是这个程序，把镜像的各段写进去；
   填发射描述符（`entry` = `__simt_launch1d_saxpy` 的地址，`gsize = {1024,1,1}`，`threads = 16`，
   `args = {x 的地址, y 的地址, 2.5 的位模式}`）写到镜像约定的地址；调用 `simt_dev_run()`。
3. **设备**：新建模型，复位 4 拍，然后一拍一拍地跑。
4. **核**：16 个线程都从 PC 0 开始执行 `crt0.S`：读 `mhartid`、设栈、进 `__simt_start`、
   写 ROI 开始标记、读描述符、间接跳转到发射器。到这里所有线程的 PC 始终相同，每条指令都是 8 线程一起执行。
5. **发射器**（生成的代码，已内联 kernel）：线程 t 的循环变量从 t 开始、步长 16。循环体 7 条指令：
   两条 `flw`、一条 `fmadd.s`、一条 `fsw`、两条 `add`、一条 `bltu`。
   同一个 slice 的 4 个线程读的 `x[i]` 是相邻的 4 个 float —— 一次存储行事务。
6. **结束**：循环完的线程返回到 `crt0`，非 0 号线程停机；0 号线程过 barrier，写 ROI 结束标记，写 `tohost`。
7. **设备**看到 `o_tohost_valid`，停止，把周期数和统计交回驱动；驱动把 event 的起止时间记成周期 × 2 ns。
8. **Python**：`enqueue_copy` 把 `y` 读回来；`queue.last_run` 里是这次发射的统计
   （p4n16 上 1024 个元素约 3200 周期，每条指令平均 7.5 个线程）。

想亲眼看第 4～6 步：`SIMT_ISSUE_LOG=issues.txt` 记录每条发射的指令；裸机程序用 `toolchain/simt trace`。

## 7. 上层：神经网络编译器

[python/simtlab/nn.py](../python/simtlab/nn.py)（约 400 行）+ [oplib/nn.cl](../oplib/nn.cl) +
[torch_frontend.py](../python/simtlab/torch_frontend.py)。

- **图**：`Graph` 是按执行顺序排好的 `Node` 列表（`linear`、`conv2d`、`maxpool2d`、`add`、`softmax`、`flatten`、激活函数）。
  `Graph.reference()` 是同一张图的 numpy 解释器——设备的输出就和它比。
- **导入**：`torch.fx.symbolic_trace` 把 `torch.nn.Module` 变成调用序列，逐个映射成 Node，权重拷成 numpy 数组；
  导入完立刻用示例输入和 PyTorch 对一次答案。
- **三个 pass**（每个都能单独关掉来量效果）：融合（`linear` + 激活 → 一个 kernel）、
  权重布局（`W[out][in]` 转置存放，让相邻线程读相邻的字）、内存规划（生命周期不重叠的中间张量共用缓冲区）。
- **执行**：每个 Node 一次 kernel 发射；`model.report()` 给出每层的周期数。
- **硬件算子**：`hw_activations=True` 时 sigmoid / leaky ReLU / ReLU6 换成 `rtl/ops` 的指令；
  近似算子（sigmoid）的"正确答案"由 `simtlab/ops.py` 里的逐位模型给出。

## 8. 常见的扩展从哪里下手

| 想做的事 | 改哪里 |
| --- | --- |
| 新的硬件配置 | 复制一个 `config/*.json`；Verilator 参数可在 `params` 里覆盖 |
| 新的硬件算子 | `rtl/ops/`（或配置里的 `rtl_overrides`）+ `simt_ops.h` 一行 + `simtlab/ops.py` 的模型（lab5） |
| 给核加一条真正的新指令 | `rtl/GPU-RTL/front/GpuDecoder.sv` 和执行通路；同时更新 `python/simtlab/isa.py`，否则审计会拒绝它 |
| OpenCL C 的新内建函数 | `runtime/device/include/simt_cl.h` |
| 新的 OpenCL 主机函数 | `runtime/host/include/CL/cl.h` + `simtcl.c`，Python 侧在 `simtlab/cl.py` 声明 |
| 新的神经网络算子 | 激活函数：`nn.register_activation`（lab6）；其它：`oplib/nn.cl` 加 kernel，`nn.py` 加 Graph 方法、`reference()` 分支和降级规则，`torch_frontend.py` 加映射 |
| 换调度策略 | `simt_cl.h` 的 `SIMT_FOR_EACH_WORK_ITEM_*` 宏和 `simtcl.c` 里填描述符的地方 |
