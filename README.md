# SIMT-Programming

**从 RTL 到 PyTorch，自己走一遍 AI 计算栈。**

这是一个教学项目。它把一颗用 SystemVerilog 写的 **SIMT 处理器核**（GPU 的执行模型：单指令多线程）
放在最底下，在它上面搭了一套完整但足够小、能读完的软件栈，让你可以用三种方式给它编程：

| 层次 | 你写什么 | 入口 |
| --- | --- | --- |
| 裸机 | C 或汇编，直接跑在所有硬件线程上 | `toolchain/simt run prog.c` |
| OpenCL | OpenCL C kernel + C / C++ 主机程序（标准 `CL/cl.h` 接口） | `examples/opencl/` |
| Python | PyOpenCL 风格的接口；PyTorch 模型导入后编译成 kernel | `toolchain/simtpy script.py` |

另外保留了一个**硬件算子接口**：你用 SystemVerilog 写一个运算单元，放进 `rtl/ops/`，
它就成为一条新指令，C、OpenCL、Python（包括神经网络编译器）都能调用。

所有程序最终都在 RTL 的周期精确仿真（Verilator）上执行，报告的每一个周期都是那份 RTL 的一个时钟沿。
没有任何"功能模型"在替硬件算数。

```text
 PyTorch 模型                         examples/python/mlp_torch.py
     │  torch.fx 追踪                 python/simtlab/torch_frontend.py
     ▼
 计算图 (Graph)   ── 融合 / 权重布局 / 内存规划 ──   python/simtlab/nn.py
     │  每层一次 kernel 发射
     ▼
 OpenCL C kernel                      oplib/nn.cl，或你自己的 .cl
     │  clBuildProgram：运行时调用编译器          runtime/host/simtcl.c → toolchain/simtcc
     ▼
 RISC-V 机器码 (RV32I + Zmmul + F + 自定义指令)    riscv64-unknown-elf-gcc + runtime/device/
     │  写入设备内存，复位，运行到 tohost
     ▼
 SIMT 核的 RTL                        rtl/GPU-RTL/ + rtl/rtl-common/ + rtl/ops/
     │  Verilator
     ▼
 周期数、每条指令实际用了几个线程、访存事务数      queue.last_run / --stats
```

## 快速开始

```sh
make device                 # Verilator 把 RTL 编成仿真设备，并编译固件（约 20 秒）
make hello                  # 16 个硬件线程各算一个平方，线程 0 打印
toolchain/simt trace examples/bare/threads.S     # 逐条指令看 SIMT：哪个 warp、哪些线程在执行

make examples               # C / C++ 的 OpenCL 主机例程
build/p4n16/examples/saxpy
build/p4n16/examples/matmul 32 matmul_unrolled

make py-env                 # Python 环境（numpy）；make py-env-torch 再加 CPU 版 PyTorch
toolchain/simtpy examples/python/saxpy.py
toolchain/simtpy examples/python/hardware_ops.py   # 软件激活函数 vs. 硬件算子
toolchain/simtpy examples/python/mlp_torch.py      # PyTorch 训练 → 在 RTL 上推理

make test                   # 回归测试（运行时、硬件算子、神经网络编译器）
```

然后按 [labs/README.md](labs/README.md) 的顺序做实验。整体设计的说明在
[docs/architecture.md](docs/architecture.md)。

## 三种编程方式一览

**裸机 C**（[examples/bare/hello.c](examples/bare/hello.c)）：每个硬件线程都从 `main(tid)` 开始执行。

```c
#include "simt.h"
unsigned squares[SIMT_THREADS];
int main(unsigned tid) {
    squares[tid] = tid * tid;        /* 所有线程"同时"执行这条 store */
    if (tid != 0) return 0;
    simt_barrier();                  /* 线程 0 等其它线程结束 */
    simt_printf("%u threads on %u lanes\n", SIMT_THREADS, SIMT_LANES);
    return 0;
}
```

**OpenCL C + C/C++ 主机**（[examples/opencl/saxpy.c](examples/opencl/saxpy.c)）：
主机程序用的是标准 OpenCL 1.2 的名字和签名，换一个真正的 OpenCL SDK 也能编译。

```c
__kernel void saxpy(__global const float *x, __global float *y, float a) {
    size_t i = get_global_id(0);
    y[i] = a * x[i] + y[i];
}
```

**Python**（[examples/python/saxpy.py](examples/python/saxpy.py)）：接口照 PyOpenCL 的样子做，
把 `import simtlab.cl as cl` 换成 `import pyopencl as cl`，同一个脚本可以驱动真 GPU。

```python
prg = cl.Program(ctx, source).build()
prg.saxpy(queue, (n,), None, x_buf, y_buf, np.float32(2.5))
print(queue.last_run["roi_cycles"])          # 这次发射用了多少个时钟周期
```

**PyTorch**（[examples/python/mlp_torch.py](examples/python/mlp_torch.py)）：

```python
graph = torch_frontend.from_torch(net, example_input)   # torch.nn.Module → 计算图
model = nn.compile(graph, queue, hw_activations=True)   # → OpenCL kernel → RISC-V
y = model(x)                                             # 算术发生在 RTL 上
print(model.report())                                    # 每层多少周期
```

## 硬件算子接口

一个算子由三部分组成，三者必须描述同一个函数：

| 部分 | 位置 | 例子（sigmoid 的分段线性近似） |
| --- | --- | --- |
| RTL | `rtl/ops/Op*.sv` | [OpSigmoid.sv](rtl/ops/OpSigmoid.sv)：定点移位加法，2 拍 |
| C 绑定 | [runtime/device/include/simt_ops.h](runtime/device/include/simt_ops.h) | `simt_sigmoid(x)` = `simt_user_op(2, x, x, x)` |
| 参考模型 | [python/simtlab/ops.py](python/simtlab/ops.py) | `ops.sigmoid_plan(x)`，与 RTL 逐位一致（`tests/test_ops.py`） |

指令编码是 custom-2（opcode `0x5b`，R4 格式，`rd = op<slot>(rs1, rs2, rs3)`），共 4 个槽位：
0 = clamp，1 = leaky ReLU，2 = sigmoid，3 = 留给你（[lab5](labs/lab5_hardware_op/README.md)）。
握手协议只有一条：一拍 `i_valid` 进，至少一拍之后一拍 `o_valid` 出，延迟随意
（[rtl/ops/SimtUserOpLane.sv](rtl/ops/SimtUserOpLane.sv)）。
不想改原文件时，在配置里用 `rtl_overrides` 换掉某个 RTL 文件（见 `config/lab5.json`）。

## 硬件配置

`config/*.json` 每个文件是一个硬件点；`CONFIG=名字`（或环境变量 `SIMT_CONFIG`）选择，
各自编译到 `build/<名字>/`。`make configs` 列出全部，`make info` 显示地址映射和 Verilator 参数。

| 配置 | 物理 lane | 线程 | 说明 |
| --- | --- | --- | --- |
| `p4n16`（默认） | 4 | 16 = 2 warp × 8 | 主存延迟 1 拍 |
| `p4n8` | 4 | 8 = 1 warp × 8 | 最小，轨迹最容易读 |
| `p8n32` | 8 | 32 = 4 warp × 8 | 两个 partition |
| `p4n16_slowmem` | 4 | 16 | 主存延迟 50 拍（源研究项目的存储条件） |
| `lab5` / `lab5_solution` | 4 | 16 | 算子槽 3 换成 lab5 的文件 / 参考解 |

## 目录

```text
rtl/            SIMT 核的 RTL（从源项目拷贝）；rtl/ops/ 是硬件算子，接线处在源码里以 `SIMT-LAB:` 注释标出
device/         把 Verilator 模型包成"设备"：内存、复位、运行、统计、波形（C 接口 simt_device.h）
runtime/device/ 跑在核上的代码：crt0.S、simt.h（裸机接口）、simt_cl.h（OpenCL C 兼容层）、kernel 发射器
runtime/host/   主机侧 OpenCL 运行时 simtcl.c（"驱动"）、CL/cl.h、镜像加载、simt-run
toolchain/      simt / simtcc / simtpy 三个命令；verilator/ 是能编译这份 RTL 的 Verilator 5.051
python/simtlab/ 配置、构建驱动、ISA 审计、cl（PyOpenCL 风格）、nn（图编译器）、torch_frontend、ops（算子参考模型）
oplib/          神经网络算子库（OpenCL C）
examples/       bare/（裸机 C、汇编）、opencl/（C、C++ 主机）、python/
labs/           六个实验：讲义、起始代码、参考解
tests/          回归测试
config/         硬件配置
reference/      源项目里与 SIMT 编程/编译有关的原始文件，原样保留，只读参考
docs/           架构说明、统计量含义、OpenCL 支持范围
```

## 依赖

- 随项目带着：Verilator 5.051（`toolchain/verilator/`，两个 `verilator_bin` 包装脚本改成了相对路径，其余未动）。
  **系统自带的 Verilator 5.032 编不了这份 RTL**（内部错误），所以构建脚本固定用项目里这一份；
  要换用别的，设 `SIMT_VERILATOR`。
- 需要系统提供：`riscv64-unknown-elf-gcc`（含 rv32if/ilp32f 的 libgcc；换前缀用 `SIMT_RISCV_PREFIX`）、
  `g++`、`make`、`python3`（工具链本身只用标准库）。
- Python 实验需要 numpy，PyTorch 实验需要 torch：`make py-env` / `make py-env-torch` 用 `uv` 装进 `.venv/`。
  `uv` 不在 PATH 上时，在（不入库的）`local.mk` 里写一行 `UV := /path/to/uv`。

## 来源、已知限制

`rtl/` 里的 SIMT 核和 `reference/` 里的参考工具拷贝自研究仓库 DU-Research-DLP-Cores；`rtl/third_party/`
（Berkeley HardFloat、FP32 exp）各自带着许可证。本项目从这份拷贝独立发展，不跟踪源项目。
在核里加入的唯一功能是 custom-2 用户算子指令：`GpuTypes.sv`、`GpuDecoder.sv`、`GpuFpBackend.sv` 三个文件里
以 `SIMT-LAB:` 注释标出的几处，加上 `rtl/ops/`（`grep -rn 'SIMT-LAB:' rtl` 可以全部列出）。

诚实的边界：

- OpenCL 是**子集**：kernel 用 GCC 加一个兼容头编译（不是 Clang 的 OpenCL 前端），不支持向量类型、
  image、double、64 位 `long`；主机 API 只实现了 [CL/cl.h](runtime/host/include/CL/cl.h) 里列出的函数，
  同步执行。完整清单见 [docs/opencl_support.md](docs/opencl_support.md)。
- 每次 kernel 发射都是一次"复位 → 运行 → tohost"，没有常驻固件，也没有操作系统。
- 核没有整数除法器（只有乘法），没有双精度；每个线程的栈默认只有 1 KiB。
- 这是教学用的仿真平台：周期数是 RTL 的真实周期，但没有做综合、时序或面积评估——那是源项目的课题。
- 神经网络编译器只覆盖 `nn.py` 里列出的算子，目的是让每个编译步骤都能被读懂和测量，不是通用部署工具。
