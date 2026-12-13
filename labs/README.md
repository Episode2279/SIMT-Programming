# 实验路线

六个实验沿着计算栈从下往上走，最后回到最底层改硬件。每个实验目录里有讲义（README）、起始代码（带 `TODO`）
和 `solution/`。讲义里的"参考数据"都是在默认配置 `p4n16` 上实测的；换配置数字会变，趋势不变。

| 实验 | 主题 | 你会写 | 用到的层 |
| --- | --- | --- | --- |
| [lab0](lab0_tour/README.md) | 认路：构建、运行、看轨迹 | 不写代码 | 全部（浏览） |
| [lab1](lab1_bare_metal/README.md) | 裸机 SIMT：线程、发散、barrier、归约 | C（`simt.h`） | RTL、固件 |
| [lab2](lab2_opencl_c/README.md) | OpenCL：kernel + C 主机程序 | OpenCL C、C | 驱动、编译器 |
| [lab3](lab3_python/README.md) | Python 主机：二维工作范围、数据相关的循环 | OpenCL C、Python | `simtlab.cl` |
| [lab4](lab4_performance/README.md) | 性能：访存合并、FMA 流水、寄存器分块 | OpenCL C | 统计、不同硬件配置 |
| [lab5](lab5_hardware_op/README.md) | 硬件算子：写 RTL，变成一条指令 | SystemVerilog | `rtl/ops`、译码、后端 |
| [lab6](lab6_ai_infra/README.md) | AI 基础设施：从 PyTorch 模型到周期数 | Python | `simtlab.nn`、算子库 |

## 准备

```sh
make device        # 仿真设备 + 固件
make py-env        # lab3 起需要 numpy；lab6 需要 make py-env-torch
make test          # 确认环境没问题
```

## 做实验时的几个习惯

- **先猜再量。** 每个实验都会让你先预测一个数（周期数、哪个版本更快），再去测。猜错的地方就是要学的地方。
- **往下看一层。** 觉得结果奇怪时，看编译出来的指令（构建目录里的 `.dis`）、看发射轨迹
  （`toolchain/simt trace`、`SIMT_ISSUE_LOG`）、看统计（[docs/statistics.md](../docs/statistics.md)）。
- **核对答案。** 设备上算出来的每个结果都应该和主机上的参考（C、numpy、PyTorch）比过。起始代码里已经带了检查。
- 程序跑不完时，运行时会打印每个线程停在哪个 PC；在 `.dis` 里查这个地址。

## 工具速查

```sh
toolchain/simt info                       # 当前配置：线程数、地址映射、Verilator 参数
toolchain/simt run prog.c [-DNAME=1]      # 编译并运行裸机程序；--stats 打印统计；--dump ADDR WORDS 看内存
toolchain/simt trace prog.c --limit 100   # 逐条指令的发射轨迹
toolchain/simtcc kernels.cl               # 只编译，打印镜像清单的位置（同目录有 .dis 和 _gen.c）
toolchain/simtpy script.py                # 用项目的 Python 环境运行脚本
SIMT_CONFIG=p8n32 <任何命令>               # 换硬件配置（先 SIMT_CONFIG=p8n32 make device）
SIMT_VERBOSE=1 <OpenCL 主机程序>           # 每次 kernel 发射打印一行周期数
```
