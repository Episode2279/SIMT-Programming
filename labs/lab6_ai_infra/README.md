# lab6：AI 基础设施 —— 从 PyTorch 模型到时钟周期

目标：把前面五个实验串起来。一个在 PyTorch 里训练的模型，经过导入、图变换、算子库、OpenCL 运行时、
编译器，最后在 RTL 上执行。你要读懂这条链上的每一环，并亲手加一个新算子贯穿全栈。
需要 `make py-env-torch`。

## 1. 跑通

```sh
toolchain/simtpy examples/python/mlp_torch.py
```

脚本在主机上用 PyTorch 训练一个三分类的小 MLP（几秒钟），然后导入、编译、在设备上推理 96 个点，
并依次打开各个编译 pass。参考数据（p4n16）：

| 配置 | 周期 | 中间张量占用 | 与 PyTorch 输出的最大差 |
| --- | --- | --- | --- |
| 不做任何 pass | 342963 | 52224 B | 2e-7 |
| + 权重布局 | 320893 | 52224 B | 2e-7 |
| + 融合 | 304770 | 27648 B | 2e-7 |
| + 缓冲区复用（默认） | 304770 | 26496 B | 2e-7 |
| + 硬件 sigmoid（近似） | 270189 | 26496 B | 3.9e-2 |

五种配置的分类准确率都是 1.000。

## 2. 读代码：四个文件

| 文件 | 行数 | 内容 |
| --- | --- | --- |
| [python/simtlab/torch_frontend.py](../../python/simtlab/torch_frontend.py) | ~120 | `torch.fx` 追踪 → `Graph`；导入后立即和 PyTorch 对答案 |
| [python/simtlab/nn.py](../../python/simtlab/nn.py) | ~430 | `Graph`/`Node`、numpy 参考解释器、三个 pass、降级成 kernel 发射、执行与报告 |
| [oplib/nn.cl](../../oplib/nn.cl) | ~120 | 算子库：每一层对应的 OpenCL kernel |
| [python/simtlab/ops.py](../../python/simtlab/ops.py) | ~50 | 硬件算子的逐位参考模型 |

边读边回答：

1. **导入。** `from_torch` 里 `traced.graph.nodes` 的每个节点有哪几种 `op`？`nn.Linear` 的权重是在哪一行变成 numpy 数组的？
   导入器最后为什么要用示例输入跑一遍 PyTorch？
2. **融合。** `fuse_activations` 在什么条件下**不**融合？（提示：`uses`。构造一个不能融合的图。）
   融合省下的是什么——从上表看省了 5% 的周期，却省了一半的中间张量内存，为什么？
3. **布局。** `oplib/nn.cl` 开头的注释解释了为什么权重要转置存放。用 lab4 学到的统计量验证：
   分别用 `transpose_weights=True/False` 编译同一个图，比较 `model.report()` 里各层的主存读事务数（mem reads 列）。
   转置发生在编译时还是运行时？代价由谁付？
4. **内存规划。** `plan_buffers` 是一个贪心算法。它为什么不让一个 kernel 的输出复用它自己输入的缓冲区？
   哪类算子其实可以原地做？
5. **报告。** `model.report()` 里第二个全连接层占了近 70% 的周期。它的工作项是 32×96，
   每个工作项内部是一个 32 次的循环。用 lab4 的方法，它还能怎么优化？
6. **硬件 sigmoid。** 输出概率变了 0.039，准确率没变。`Graph.reference(x, hw_activations=True)` 的作用是什么？
   如果没有它，你怎么区分"近似带来的差异"和"实现写错了"？

## 3. 任务：让一个新激活函数贯穿全栈

Hardtanh（`clamp(x, -1, 1)`）在四个层次上各有一个名字：

| 层次 | 名字 |
| --- | --- |
| PyTorch | `torch.nn.Hardtanh` |
| 图节点 | 激活 `"hardtanh"` |
| OpenCL kernel | 表达式 `fmin(fmax(v, -1.0f), 1.0f)` |
| 硬件算子 | `simt_clamp(v, -1.0f, 1.0f)`（槽位 0，`OpClamp.sv`） |

填 [hardtanh.py](hardtanh.py) 的两个 TODO，把它们连起来：

```sh
toolchain/simtpy labs/lab6_ai_infra/hardtanh.py
```

脚本会用一个含 Hardtanh 的 PyTorch 模型检查三种编译配置的输出，并打印周期数。
做完后读 `nn.register_activation` 的实现：它替你生成了哪些 kernel？
（对照 `oplib/nn.cl` 里的 `ACTIVATION_KERNELS` 宏。）

参考数据：分离 kernel 105989 周期，融合 103963，融合 + 硬件算子 100983。
硬件算子在这里只省了 3%——和 lab5 的结论一致吗？时间主要花在哪一层的哪个循环上？

## 4. 开放题（没有参考解）

按难度递增，挑一个做：

1. **卷积融合。** 现在只有 `linear` 能融合激活。给 `conv2d` 加上（需要在 `oplib/nn.cl` 里参数化卷积 kernel，
   并扩展 `fuse_activations`）。用 `tests/test_nn.py` 的 CNN 测试验证，量出收益。
2. **新算子：平均池化。** 需要改四处：`oplib/nn.cl`（kernel）、`Graph`（方法和 `reference` 分支）、
   `CompiledModel`（降级规则）、`torch_frontend.py`（映射）。先写测试，再写实现。
3. **批量卷积。** 现在卷积每张图发射一次（`Step.images`）。改成一次发射处理整个 batch，
   注意不能用除法从线性编号里拆出图像号（核没有除法器）——参考 `simt_cl.h` 里 N 维调度宏的做法。
4. **寄存器分块的全连接层。** 把 lab4 的 `matmul_two_rows` 思路用到 `DENSE` kernel 上，
   让编译器在输出特征数为偶数时自动选用。
5. **int8 量化。** 核有整数乘法。设计一个量化的全连接 kernel（int8 权重、int32 累加、移位缩放），
   在导入时做训练后量化，比较周期数和准确率。这一题的"参考模型"该怎么写？

## 5. 回头看

做完六个实验，试着不看资料回答（答不上来的，回到对应的实验）：

- 一个 `float` 乘加，从 PyTorch 的 `nn.Linear` 到 FMA 流水线的寄存器，中间经过了哪些表示形式？各由哪个工具转换？
- 这台机器上，决定一个 kernel 快慢的三个最重要的因素是什么？各用哪个统计量来观察？
- "把算子做成硬件"和"在编译器里做优化"，各自适合解决什么问题？
- 如果要把这个栈搬到一颗真正的芯片上，哪些部分原样可用，哪些必须重写？
