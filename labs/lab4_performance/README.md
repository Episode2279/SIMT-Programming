# lab4：性能

目标：同一个算法（矩阵乘 C = A·B），同样多的乘加，周期数可以差一倍以上。学会从统计量里读出时间花在哪，
并针对这台机器的两个特点改写 kernel：**访存按行合并**、**FMA 是 5 级流水**。

工具：[bench.py](bench.py) 运行 [examples/opencl/matmul.cl](../../examples/opencl/matmul.cl) 里的所有 kernel
和你写在 [my_kernels.cl](my_kernels.cl) 里的 kernel，逐个核对结果并打印统计。

```sh
toolchain/simtpy labs/lab4_performance/bench.py          # n = 32
toolchain/simtpy labs/lab4_performance/bench.py 64       # 更大的矩阵（慢一些）
```

参考数据（n = 32，32768 次乘加，p4n16）：

| kernel | 周期 | 周期/FMA | 线程级指令/FMA | 主存读事务 |
| --- | --- | --- | --- | --- |
| `matmul` | 59390 | 1.81 | 7.20 | 19176 |
| `matmul_rowwise` | 67610 | 2.06 | 7.20 | 43752 |
| `matmul_pointers` | 66853 | 2.04 | 8.14 | 19176 |
| `matmul_unrolled` | 51008 | 1.56 | 6.17 | 19176 |
| `matmul_two_rows`（任务 3 的参考解） | 44172 | 1.35 | 5.58 | 15080 |
| `matmul_four_rows`（参考解） | 31972 | 0.98 | 4.27 | 13032 |

理论上限：4 条 lane，每条每拍最多完成一次 FMA，即 0.25 周期/FMA。

## 1. 读表

先读四个 kernel 的源码和注释，然后回答：

1. `matmul` 和 `matmul_rowwise` 的指令数完全一样（7.20），周期却差 14%。差在哪一列？
   为什么交换两个维度会让读事务翻倍还多？（画出一个 slice 的 4 条 lane 在第 k 次迭代读的 4 个地址。）
2. `matmul_pointers` 是"手工优化"：用指针递增代替下标乘法。结果指令反而更多、更慢。
   对比两者的反汇编（`prg.build_dir` 下的 `.dis`，找 `__simt_launchnd_matmul` 调用的函数体）——
   编译器对原版做了什么你没想到的事？教训是什么？
3. `matmul_unrolled` 每次 FMA 的指令更少（循环开销摊薄），但更重要的是 4 个部分和互不依赖。
   `sum += a*b` 的每一步都要等上一步的结果，而 FMA 要 5 拍。画出两种写法下 FMA 流水线里同时有几条指令。
4. 减少线程数再量一次（`SIMT_THREADS=8`、`4`）。周期数和线程数是什么关系？从 16 减到 8 为什么只慢了三成多？

## 2. 换一台机器

```sh
SIMT_CONFIG=p4n16_slowmem make device
SIMT_CONFIG=p4n16_slowmem toolchain/simtpy labs/lab4_performance/bench.py
SIMT_CONFIG=p8n32 make device
SIMT_CONFIG=p8n32 toolchain/simtpy labs/lab4_performance/bench.py
```

- `p4n16_slowmem`：主存延迟从 1 拍变成 50 拍。**先预测**哪个 kernel 受的影响最大、排名会不会变，再量。
- `p8n32`：lane 和线程都翻倍。周期数减半了吗？没减半的部分是什么？

## 3. 任务：寄存器分块

在 [my_kernels.cl](my_kernels.cl) 里实现 `matmul_two_rows`：一个工作项算 C 的**两行**同一列的两个元素。
这样 `b[k][col]` 只读一次、用两次：每 2 次 FMA 需要 3 次 load，而不是 4 次。

要点：

- 工作范围还是 n×n（`bench.py` 不用改）；行号为奇数的工作项直接 `return`。
- 两个部分和放在两个局部变量里，循环体里先把 `b` 的值读进一个局部变量。

量出来以后：

1. 读事务从 19176 降到了多少？和你按"每 2 次 FMA 3 次 load"算出来的相符吗？
2. 一半的工作项什么都不做就返回了。这会造成发散吗？threads/instruction 掉了多少？为什么代价这么小？
3. 继续推：四行一组、k 方向再展开 2 次（8 个部分和）。寄存器够用吗？（RV32F 有 32 个浮点寄存器。）
   参考解里的 `matmul_four_rows` 做到了 0.98 周期/FMA。再往下，瓶颈是什么？

## 4. 选做

- 画 roofline：横轴"每次 FMA 的访存事务数"，纵轴"周期/FMA"，把所有 kernel 和两种存储延迟的点画上去。
- 在 `p4n16_slowmem` 上，什么样的 kernel 结构最划算？（提示：让尽可能多的 load 同时在途。
  配置里 `LOADS_PER_SLICE=4`：每个 slice 最多 4 条 load 指令在途。）
- 源项目的研究问题正是这一类：见 [rtl/GPU-RTL/README.md](../../rtl/GPU-RTL/README.md) 里 "fair point" 的各个开关。
  挑一个（比如 `WARP_SLICES`），在配置文件的 `params` 里改掉，重新 `make device`，量它对 `matmul` 的影响。

参考解：[solution/my_kernels.cl](solution/my_kernels.cl)
（`toolchain/simtpy labs/lab4_performance/bench.py 32 labs/lab4_performance/solution/my_kernels.cl`）。
