# 来源记录

本项目的硬件和一部分工具拷贝自研究仓库 **DU-Research-DLP-Cores**（三种数据并行核 RVV / GPU SIMT / MIMD
的对比研究）。这里记录拷了什么、放在哪、改了什么，以便以后与上游对照或同步。

- 上游提交：`d7c034858acbf65d71ee16ea2942ec1f9c981290`（2026-12-13，"bug fix"）。
  拷贝是在这次提交之前从工作区做的；提交之后逐文件比对过，`rtl/` 和 `reference/` 里的上游文件与该提交
  完全一致（除下面"改动"列出的三个文件）。
- 逐文件校验和：[PROVENANCE.sha256](PROVENANCE.sha256)（`sha256sum -c PROVENANCE.sha256` 可复核；
  其中三个被改动的 RTL 文件的校验和是改动后的）。

## 拷贝内容

| 上游路径 | 本项目路径 | 说明 |
| --- | --- | --- |
| `GPU-RTL/` | `rtl/GPU-RTL/` | SIMT 核，全部文件 |
| `rtl-common/` | `rtl/rtl-common/` | 共享的 FP、整数、寄存器堆、LSU、cache、TCDM 等，全部文件 |
| `RVV-RTL/common/RvvTypes.sv`、`RVV-RTL/exe/fp/{RvvFpFma,RvvFpSharedFma,RvvFpExpApprox}.sv` | `rtl/RVV-RTL/` | SIMT 核的 filelist 引用的四个文件 |
| `third_party/hardfloat/`、`third_party/hard-arith/` | `rtl/third_party/` | Berkeley HardFloat、FP32 exp（各自带许可证和来源说明） |
| `docs/ssr_frep.md` | `rtl/GPU-RTL/ssr_frep.md` | GPU-RTL/README.md 引用的 SSR/FREP 说明 |
| `workloads/{runtime,software_stack,compiler,ml,toolchain}`、`workloads/{README.md,registry.py}` | `reference/workloads/` | 启动代码、链接脚本、`gpu_simt.h`、仿真 harness、OpenCL AOT 软件栈、PyTorch/MLIR 前端（不含 official HPL/HPCG 和 IREE 运行时） |
| `tools/lib/`、`tools/checks/gpu/`、`tools/workflows/run_experiment.py`、`tools/README.md` | `reference/tools/` | 实验流程和 kernel 镜像构建脚本、GPU 定向检查 |
| `tests/assumption1/` 中与 GPU 有关的 kernel 和观测器、`tests/dlpbench/`、`tests/rtl/gpu_*`、`tests/{link.ld,start.s}` | `reference/tests/` | 上游的 SIMT 程序和 testbench |
| 上游使用的 OSS CAD Suite 精简提取（Verilator 5.051 devel "(mod)"） | `toolchain/verilator/` | 两个 `verilator_bin` 包装脚本改成了相对路径，其余未动 |

`reference/` 只作参考，本项目的构建不读取它。本项目自己的工具是在读懂这些文件的基础上重写的精简版，
对应关系：

| 本项目 | 参考的上游文件 |
| --- | --- |
| `runtime/device/crt0.S` | `reference/workloads/runtime/startup.s` |
| `runtime/device/include/simt.h` | `reference/tests/dlpbench/gpu_simt.h`（指令编码相同，名字重起） |
| `device/simt_device.cpp` | `reference/workloads/runtime/external_sim.cpp`（存储器时序相同）、`reference/tests/assumption1/gpu_issue_observer.hpp` |
| `runtime/host/simtcl.c`、`runtime/device/include/simt_cl.h` | `reference/workloads/software_stack/{opencl_runtime.c,kernels.cl,abi.h}`（思路：AOT、grid-stride；实现不同） |
| `python/simtlab/isa.py` | `rtl/GPU-RTL/front/GpuDecoder.sv`、`reference/workloads/compiler/fp64_isa.py` |
| `python/simtlab/config.py` 的参数表 | `reference/tools/lib/{base_profile.py,fair_point.py,memory_config.py}` |
| `python/simtlab/nn.py`、`torch_frontend.py` | `reference/workloads/compiler/frontend.py`（PyTorch → 图 → 生成代码的路线；实现不同） |

## 对上游 RTL 的改动

全部改动在 [rtl/simt-lab.patch](rtl/simt-lab.patch)（`diff -u 上游 本项目`），源码里以 `SIMT-LAB:` 注释标出：

| 文件 | 改动 |
| --- | --- |
| `rtl/GPU-RTL/common/GpuTypes.sv` | 新增操作码 `GPU_FP_OP_USER` |
| `rtl/GPU-RTL/front/GpuDecoder.sv` | 译码 custom-2（`0x5b`，R4 格式）：三个 FP 源、一个 FP 目的，槽位号放在舍入模式字段里传给后端 |
| `rtl/GPU-RTL/exe/fp/GpuFpBackend.sv` | 每条 lane 例化 `Simt_userOpLane`；用户算子与 DIV/SQRT 共用"可变延迟"上下文（同一时刻一个 partition 只有一个在途） |

新增文件：`rtl/ops/*.sv`（算子和槽位封装）、`rtl/filelist.f`（上游 `GPU-RTL/filelist_pwidth.f` 加前缀 `rtl/`，
并在 `GpuFpBackend.sv` 之前插入 `rtl/ops/` 的五个文件）。

核的参数取上游"fair point"的开关组合（`RF_COLLECT_OVERLAP`、`WARP_SLICES=2`、`HEAD_INT_PRIORITY`、
`LOADS_PER_SLICE=4`、min-PC 分组等），存储侧取最简单的组织（共享 LSU、无数据 cache、理想取指端口）；
完整参数表由 `make info` 打印，定义在 `python/simtlab/config.py`。上游的 FP64、指令 cache、数据 cache、
scratchpad/DMA、SSR/FREP 都还在 RTL 里，只是默认配置没有打开（可通过配置文件的 `params` 传 Verilator 参数，
但本项目的 harness 和运行时没有针对它们验证过）。

## 与上游同步

1. 把上游新版本的 `GPU-RTL/`、`rtl-common/` 等拷到 `rtl/` 下覆盖。
2. `patch -p1 < rtl/simt-lab.patch`（路径前缀 `upstream/` → `simt-lab/`，必要时手工合并三个文件）。
3. 若上游的 `GPU-RTL/filelist_pwidth.f` 变了，按上面的规则重新生成 `rtl/filelist.f`。
4. `make device && make test`。
