# 交接说明（给下一个接手的 agent）

SIMT-Programming 是一个**教学项目**：最底下是一颗 SystemVerilog 写的 SIMT 处理器核（GPU 的执行模型），
上面是一套小到能读完的软件栈，可以用裸机 C/汇编、OpenCL C + C/C++ 主机、Python（PyOpenCL 风格 + PyTorch 导入）
三种方式给它编程，并留有用 RTL 写硬件算子的接口。所有程序都在 Verilator 的周期精确仿真上执行。

面向人的介绍在 [README.md](README.md)，设计说明在 [docs/architecture.md](docs/architecture.md)，
实验讲义在 [labs/README.md](labs/README.md)。本文件只写**接手时不容易从代码里看出来的东西**。

## 与用户协作的约定

- 用户用中文交流；讲义、README、docs 都是中文，代码注释和提交信息是英文。保持这个分工。
- **git 由 agent 负责**：直接提交到 `main`，仓库只保留 `main` 一个分支，不另开分支、不开 PR。
  提交信息末尾按会话给出的 attribution 加 trailer。
- **推送**：远端是 `origin`（GitHub，HTTPS）。到目前为止 agent 会话里没有可用的 GitHub 凭据
  （`git push` 报 "could not read Username"），每次都是用户在自己的终端执行 `git push origin main`。
  先试一次普通的 `git push origin main`；失败就告诉用户有几个提交待推，**不要**去找别的凭据通道
  （借用其它 VS Code 会话的 socket 之类的做法被权限系统拒绝过）。
- **用户自己在做实验**。`labs/labN_*/` 顶层的起始文件（如 `lab1_bare_metal/dot.c`）里出现未提交的改动时，
  那是用户的练习答案：不要提交、不要还原、不要替他把 TODO 填完，除非他要求。参考解在各实验的 `solution/` 里。
- 项目从源研究仓库（`~/Desktop/working/DU-Research-DLP-Cores`）拷贝后**独立发展，不跟踪上游**；
  用户明确要求不保留上游对照记录（来源说明、校验和、对上游的 diff 都已删除），不要再加回来。
- 改了行为就同步改对应的讲义和 docs——这个项目的文档是给学生照着做的，文档里的命令和数字必须是真的。

## 一分钟上手

```sh
make device        # Verilator 编 RTL + 编固件，约 20 秒，产物在 build/p4n16/
make hello         # 最小的裸机程序
make test          # 23 个回归测试，约 25 秒；改完任何东西都跑一遍
make run-examples  # 所有例程（裸机、C、C++、Python）
make info          # 当前配置的地址映射和 Verilator 参数
```

- 换硬件配置：`CONFIG=p4n8 make test`（或环境变量 `SIMT_CONFIG`），各配置编到 `build/<名字>/`。
  动了 RTL、设备或运行时之后，至少在 `p4n16`、`p4n8`、`p8n32`、`p4n16_slowmem` 上都跑一遍 `make test`。
- 单跑一个测试：`toolchain/simtpy -m unittest tests.test_ops -v`。
- Python 一律通过 `toolchain/simtpy` 运行（它设好 `PYTHONPATH` 并使用 `.venv/`）。
  `.venv/` 已装 numpy 和 CPU 版 torch；重建用 `make py-env` / `make py-env-torch`，
  `uv` 不在 PATH 上，路径写在不入库的 `local.mk` 里。
- 其它环境变量：`SIMT_VERILATOR`、`SIMT_RISCV_PREFIX`、`SIMT_TRACE`（波形路径）、`SIMT_QUIET`、`SIMT_HOME`、`SIMT_PYTHON`。

## 改什么去哪里

| 要做的事 | 位置 |
| --- | --- |
| 硬件配置、地址映射、Verilator 参数 | `config/*.json`，`python/simtlab/config.py` |
| 构建流程（设备、固件、kernel 编译、发射器生成、链接脚本、镜像） | `python/simtlab/build.py` |
| 命令行 `simt` / `simtcc` | `python/simtlab/cli.py`，入口脚本在 `toolchain/` |
| 仿真设备（内存、复位、运行、统计、波形、发射日志） | `device/simt_device.{h,cpp}` |
| 核上的启动代码、libc、kernel 发射器 | `runtime/device/`（`crt0.S`、`simt_libc.c`、`simt_rt_cl.c`） |
| 裸机接口 / OpenCL C 兼容层 / 算子的 C 绑定 | `runtime/device/include/{simt.h,simt_cl.h,simt_ops.h}` |
| 主机侧 OpenCL 运行时（标准 CL 1.2 子集 + `clSimt*` 扩展） | `runtime/host/simtcl.c`，`runtime/host/include/CL/cl.h` |
| Python 绑定（ctypes） | `python/simtlab/cl.py` |
| 神经网络图编译器、PyTorch 前端 | `python/simtlab/nn.py`，`torch_frontend.py`，kernel 库 `oplib/nn.cl` |
| 合法指令集（最终 ELF 的 ISA 审计） | `python/simtlab/isa.py` |
| 硬件算子 | `rtl/ops/`，见下 |

`reference/` 是从源项目原样拷来的参考工具，**构建不读取它**，不要改，也不要把它当成本项目的实现去调试。
`toolchain/verilator/` 是随项目带的 Verilator 5.051（已入库）。

## 必须知道的机制

- **线程模型**：每个硬件线程（`mhartid`）都从 PC 0 开始；`crt0.S` 给每个线程分栈后调用入口，
  非 0 号线程结束时 `ebreak`，0 号线程过 barrier 后写 `tohost` 结束仿真。
- **每次 kernel 发射 = 复位 → 运行到 tohost**。核里没有常驻固件，跨发射保留下来的只有内存。
- **地址映射（p4n16）**：代码 0–0x100000；系统数据 0x100000 起；MMIO 在 0x10ffc0–0x10fff8
  （mark、cycle、uart、tohost）；堆 0x110000–0x1fc000；栈到 0x200000，**每线程只有 1 KiB**。
- **ISA**：RV32I + Zmmul + F + 自定义指令。**没有整数除法器、没有 double、没有 64 位 long**。
  除数是变量的 `/`、`%` 会落到 libgcc 的软件除法（很慢，`simtcc` 会提示）。
- **OpenCL kernel 用 GCC 编译**（`riscv64-unknown-elf-gcc` + 兼容头 `simt_cl.h`），不是 Clang 的 OpenCL 前端。
  `get_global_id` 的三个值放在保留寄存器 s9/s10/s11 里（`-ffixed-*`）。支持范围见 `docs/opencl_support.md`。
- **硬件算子**：custom-2（opcode `0x5b`，R4），4 个槽位：0 clamp、1 leaky ReLU、2 sigmoid（PLAN 近似）、3 留给 lab5。
  一个算子 = RTL（`rtl/ops/Op*.sv`）+ C 绑定（`simt_ops.h`）+ Python 参考模型（`python/simtlab/ops.py`），
  三者必须逐位一致，由 `tests/test_ops.py` 检查。握手：一拍 `i_valid` 进，至少一拍后一拍 `o_valid` 出。
  算子与 DIV/SQRT 共用"可变延迟"上下文，同一时刻一个 partition 只有一条在途。
- **对核 RTL 的改动只有接算子这一处**，在 `GpuTypes.sv`、`GpuDecoder.sv`、`GpuFpBackend.sv` 里以 `SIMT-LAB:` 标出
  （`grep -rn 'SIMT-LAB:' rtl`）。再改核的 RTL 时沿用这个标记。
  `rtl/filelist.f` 的顺序有意义：`rtl/ops/` 的文件必须排在 `GpuFpBackend.sv` 之前。
- 配置里的 `rtl_overrides` 可以替换某个 RTL 文件而不动原文件（`config/lab5.json` 就是这么换掉槽 3 的）。

## 踩过的坑

- 系统的 `/usr/bin/verilator`（5.032）编这份 RTL 会报内部错误，构建脚本固定用 `toolchain/verilator/`，不要"顺手"换回去。
- `device/simt_device.cpp` 故意不调用 `top->final()`（RTL 的 final 块只会打印研究用的计数器）；
  RTL 的 `$fatal`/`$stop` 通过 `VL_USER_FATAL`/`VL_USER_STOP` 变成 C++ 异常，对应状态 `SIMT_RUN_FATAL`。
- `__simt_launch` 这个符号由链接脚本提供（`.simt_launch` NOLOAD 段）；在 C 里给它写定义会被编译器常量折叠。
- 默认周期上限是 500 万；超时多半是死循环或线程没到 barrier，不要先去调大上限。
  "all threads halted" 通常是非法指令或访存越界。
- 写性能对比用的裸机程序时，只写不读的 `static` 数组会让 GCC 把整个计算删掉，周期数会小得离谱。
- 波形是 VCD，每周期约 30 KB，只对很短的程序开；需要 `make device TRACE=1`。本机没有装波形查看器。
- `tests/test_ops.py` 里槽 3 的"未实现返回 NaN"断言在配置覆盖了 `rtl/ops/OpUser3.sv` 时会跳过，这是有意的。

## 用来判断"没弄坏"的参考数字（p4n16）

| 程序 | 周期 |
| --- | --- |
| `make hello` | 4292 |
| saxpy，n = 1024 | 3178 |
| matmul 32×32：基本版 / `matmul_unrolled` / `four_rows` | 59390 / 51008 / 31972 |
| `mlp_torch.py`：软件激活 → 硬件算子 | 342963 → 270189 |

硬件 sigmoid 相对软件实现约 14×；lab5 参考解（融合 FMA-ReLU）约 1.12×。
这些数字在 RTL、编译选项或运行时变了之后会变；变了要能解释原因，并更新讲义里引用它们的地方。

## 当前状态（2026-12-19）

- 功能完整：lab0 导览加六个实验（lab1–lab6）的讲义、起始代码、参考解都在；23 个回归测试在全部配置上通过。
- 本地 `main` 可能领先 `origin/main`（等用户推送），开工先看 `git status -sb`。
- 没有排期中的开发任务。可以考虑但用户没有要求的方向：TensorFlow 前端（目前只有 PyTorch）、
  更多 `oplib` 算子、给算子接口加整数寄存器版本。做之前先问用户。
