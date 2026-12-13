# lab1：裸机 SIMT 编程

目标：不借助任何运行时，直接面对硬件线程。理解 SIMT 的三件事——线程怎样分工、发散的代价、线程之间怎样同步和汇总。

接口只有一个头文件：[runtime/device/include/simt.h](../../runtime/device/include/simt.h)，先读一遍（120 行）。

## 1. 分工：stride

所有线程执行同一个 `main(tid)`。让它们做不同的事，唯一的依据是 `tid`。最常用的写法：

```c
for (unsigned i = tid; i < N; i += SIMT_THREADS) work(i);    /* 线程 t 拥有 t, t+T, t+2T, ... */
```

**预测**：16 个线程执行 `x[i] = …` 这条 store 时，主存看到几次写事务？16 次？4 次？
用 [examples/bare/threads.S](../../examples/bare/threads.S) 验证：

```sh
toolchain/simt run examples/bare/threads.S --stats      # 看 write_transactions 和 lane_accesses
```

把 `threads.S` 里的 `slli t1, a0, 2` 改成 `slli t1, a0, 6`（每个线程隔 64 字节写一个字，记得把 `.space` 也放大），
再看 `write_transactions`。解释差别。（[docs/statistics.md](../../docs/statistics.md)）

## 2. 发散

```sh
toolchain/simt run examples/bare/divergence.c
```

[divergence.c](../../examples/bare/divergence.c) 对每个元素按数据的符号走两条分支之一，两条分支一样长。
三种数据：全正、前一半负后一半正、正负交替。**先预测**三者的周期数关系，再运行。

参考数据（p4n16）：

| 数据 | 周期 |
| --- | --- |
| uniform（全正） | 15765 |
| blocks（前半负、后半正） | 15702 |
| alternating（正负交替） | 31072 |

问题：

1. 为什么 blocks 和 uniform 一样快？（想想线程 t 拿到的是哪些下标。）
2. alternating 为什么恰好是两倍左右？用轨迹验证你的解释：
   `toolchain/simt trace examples/bare/divergence.c --from-cycle 60000 --limit 80`，
   看线程列里 `#` 的形状。
3. 如果改成"线程 t 处理连续的一段"（block 分工），alternating 会变好还是变坏？blocks 呢？
4. 写一个无分支的版本（两边都算，再用算术选择；或者想办法用 `simt_fmax`），它在三种数据上的周期数是多少？
   什么时候"两边都算"划算？

## 3. 任务：点积

起始代码 [dot.c](dot.c)，三个 TODO：

```sh
toolchain/simt run labs/lab1_bare_metal/dot.c           # 退出码 0 = 结果正确
```

- TODO 1：每个线程累加自己的元素。用 `simt_fma`，看一眼反汇编确认循环里是一条 `fmadd.s`
  （构建目录在 `build/p4n16/programs/dot-…/dot.dis`）。
- TODO 2：把各线程的部分和合起来，先用内存 + `simt_barrier()`（方案 A），再用 `simt_reduce_add()`（方案 B）。
- TODO 3：把 `simt_roi_end()` 放对位置，让 `roi_cycles` 只统计并行部分。

参考数据：并行部分方案 A 约 6900 周期，方案 B 约 6700 周期；检查用的单线程循环约 5 万周期
（[examples/bare/reduce.c](../../examples/bare/reduce.c) 把三种做法放在一起比较）。

问题：

1. 方案 A 里为什么 `simt_barrier()` 不能省？省掉以后结果会错成什么样？试一试。
2. 16 个线程比 1 个线程快了大约 8 倍，而不是 16 倍。上限由什么决定？（lane 有几条？）
   换成 `SIMT_CONFIG=p8n32`（先 `SIMT_CONFIG=p8n32 make device`）再量一次。
3. 浮点加法不满足结合律。这个程序为什么敢用 `==` 比较并行结果和串行结果？把数据换成 `0.1f * i` 会怎样？

## 4. 选做

- 用 `simt_reduce_max` 求数组最大值及其下标。
- 写一个故意死锁的程序（比如只有一半线程调用 `simt_barrier()`，另一半在自旋等一个内存标志），
  看运行时怎么报告；再想想 crt0 里线程 0 的那个 barrier 为什么不会死锁。
- `make device TRACE=1` 后 `toolchain/simt run examples/bare/threads.S --trace wave.vcd`，
  用 GTKWave 或 Surfer 打开，找到 `o_dbg_issue_pop_valid` / `o_dbg_issue_pop_mask`，和 `simt trace` 的文字轨迹对上。
  （波形记录全部信号，每个周期约 30 KB：只对几百周期的小程序用。本机没有装波形查看器，需要自己装一个。）

参考解：[solution/dot.c](solution/dot.c)（`-DVARIANT_A` 切换方案 A）。
