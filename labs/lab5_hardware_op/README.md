# lab5：硬件算子 —— 写一段 RTL，让它成为一条指令

目标：走一遍"软硬件协同设计"的最小闭环：用 SystemVerilog 实现一个运算单元，接进处理器，
从 C / OpenCL / Python 调用它，对照参考模型验证，最后量它到底快了多少。

## 1. 已有的三个算子

先运行，再读代码：

```sh
toolchain/simtpy examples/python/hardware_ops.py
```

参考数据（4096 个元素，p4n16；"算子本身"= 总周期减去空循环 `copy` 的周期）：

| 函数 | 软件实现 | 硬件算子 | 算子本身：软件 → 硬件（周期/元素） |
| --- | --- | --- | --- |
| sigmoid | `1/(1+exp(-v))`：exp 单元 + 加法 + 除法 | [OpSigmoid.sv](../../rtl/ops/OpSigmoid.sv)：定点分段线性，2 拍，**近似**（误差 < 0.019） | 6.26 → 0.44 |
| leaky ReLU | `fmax(v, 0.125f*v)` | [OpLeakyRelu.sv](../../rtl/ops/OpLeakyRelu.sv)：指数域减 3，1 拍 | 0.94 → 0.31 |
| ReLU6 | `fmin(fmax(v,0),6)` | [OpClamp.sv](../../rtl/ops/OpClamp.sv)：两次比较，1 拍 | 0.69 → 0.32 |

按这个顺序读 RTL（由易到难），每个文件开头的注释说明了它的思路：

1. `OpClamp.sv`：不用浮点单元怎么比较两个 IEEE-754 数？
2. `OpLeakyRelu.sv`：乘以 2 的幂为什么不需要乘法器？哪些输入要特殊处理？
3. `OpSigmoid.sv`：浮点 → 定点 → 分段线性 → 浮点。对照 [python/simtlab/ops.py](../../python/simtlab/ops.py)
   里的 `sigmoid_plan`，两边的每个常数应该一一对应。

再读接线的三处（都以 `SIMT-LAB:` 注释标出，全部改动在 [rtl/simt-lab.patch](../../rtl/simt-lab.patch)）：

| 位置 | 做什么 |
| --- | --- |
| [rtl/GPU-RTL/front/GpuDecoder.sv](../../rtl/GPU-RTL/front/GpuDecoder.sv) | 把 custom-2（opcode `0x5b`）译成"一个 FP 请求，三个 FP 源，一个 FP 目的" |
| [rtl/GPU-RTL/exe/fp/GpuFpBackend.sv](../../rtl/GPU-RTL/exe/fp/GpuFpBackend.sv) | 把请求分发给每条 lane 的算子槽，收集结果 |
| [rtl/ops/SimtUserOpLane.sv](../../rtl/ops/SimtUserOpLane.sv) | 按槽位号选算子；握手协议的定义和检查 |

软件这边：[simt.h](../../runtime/device/include/simt.h) 的 `simt_user_op` 宏用 `.insn r4` 直接拼出指令；
[simt_ops.h](../../runtime/device/include/simt_ops.h) 给每个槽起名字；
[python/simtlab/isa.py](../../python/simtlab/isa.py) 的 ISA 审计认识这个 opcode。

问题：

1. 一条 `simt_sigmoid(x)` 指令在 8 线程的 warp 上执行，`Simt_opSigmoid` 被例化了几份？一共被调用几次、分几拍？
2. `tests/test_ops.py` 要求 RTL 和 Python 模型**逐位相同**，而不是"误差小于某个值"。对近似算子，为什么这样的要求更有用？
3. sigmoid 的硬件版快了 14 倍，但它算的不是同一个函数。`examples/python/mlp_torch.py` 的最后一行配置
   展示了这对一个真实模型的影响——什么情况下可以接受？

## 2. 任务：槽位 3 —— 融合乘加 ReLU

实现 `o_result = max(a * b + c, 0)`：全连接层的一步累加再接 ReLU，一条指令完成。

你的工作文件是 [OpUser3.sv](OpUser3.sv)（里面有提示）。配置 `lab5` 会用它替换 `rtl/ops/OpUser3.sv`，原文件不用动：

```sh
SIMT_CONFIG=lab5 make device                                         # 重新生成仿真设备（约 20 秒）
SIMT_CONFIG=lab5 toolchain/simtpy labs/lab5_hardware_op/check.py     # 功能检查 + 性能对比
```

[check.py](check.py) 先用 1000 组输入（含边界情况）核对功能，再比较两个 kernel：
`fmax(x*scale + shift, 0)`（两条指令）和你的算子（一条指令）。

握手协议（唯一的规则）：`i_valid` 高一拍，操作数只在那一拍有效；之后至少一拍，用一拍 `o_valid` 给出结果。
违反协议时仿真会停下并指出原因（`SimtUserOpLane.sv` 末尾的检查）——故意违反一次看看：
让 `o_valid` 和 `i_valid` 同拍为高，运行 `check.py`。

提示：不要自己写浮点乘法器。核里实现 `fmadd.s` 的那个模块（`Rvv_fpFma`）可以直接例化，它是 5 级流水。

## 3. 量出来以后

参考解的数据（p4n16）：软件 14508 周期，硬件 12969 周期，**只快 1.12 倍**。

1. 两个 kernel 的 warp 级指令数差多少（`check.py` 会打印）？每个元素省了一条指令，周期却没有省出一条指令的时间。
   算一算：FMA 5 拍 + fmax 1 拍，对比你的算子 6 拍——**延迟**根本没变。那快出来的 12% 是哪来的？
2. 更重要的限制：读 `GpuFpBackend.sv` 里 `req_is_user` 出现的地方。用户算子走的是和 DIV/SQRT 相同的
   "可变延迟"通道：一个 partition 同一时刻只能有**一个**在途。而普通的 `fmadd.s` 可以连续发射、同时有多条在流水线里。
   对一个 6 拍的算子，这意味着什么？对 1 拍的算子呢？（回头看第 1 节的表：哪些算子收益大？）
3. 所以"做成硬件"什么时候划算？从第 1 节和这个任务里总结出两三条判断标准
   （算子替代了多少条指令/多少拍？它自己的延迟？调用它的循环里别的开销占多少？精度要求？）。
4. 面积不是免费的：每条 lane 都例化了一份。参考解为每条 lane 增加了一整个 FMA。
   本项目没有综合流程，但源项目有（Yosys/ASAP7）——如果要评估，你会比较哪两个设计点？

## 4. 选做

- 把你的算子接进神经网络编译器：在 `nn.py` 的融合 pass 里识别 `linear` + `relu`，
  最后一步累加改用 `simt_user_op(3, …)`（提示：只有最后一步，循环里的其它步仍是 `fmadd.s`）。
- 设计一个真正多拍的算子（状态机而不是流水线），比如用移位加法做的定点乘法，体会握手协议对延迟不作要求的好处。
- 给槽位再加 4 个：`funct3` 目前要求为 0，译码器里放开它需要改哪些地方？（别忘了 `isa.py`。）
- 让固定延迟的用户算子像 FMA 一样可以流水执行（多条在途）。这要改 `GpuFpBackend.sv` 的完成队列逻辑，
  难度明显更高；先读懂那里 FMA 和 EXP 两条定长流水是怎么避免同拍完成的。

参考解：[solution/OpUser3.sv](solution/OpUser3.sv)，配置 `lab5_solution`
（`SIMT_CONFIG=lab5_solution make device`，然后同样运行 `check.py`）。
