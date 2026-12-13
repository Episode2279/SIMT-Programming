# lab2：OpenCL —— kernel 和 C 主机程序

目标：用标准的 OpenCL 编程模型给 SIMT 核编程，并且看清楚模型背后的每一步：
缓冲区在哪、kernel 何时被编译、工作项怎样变成硬件线程上的循环。

先读两个文件：

- [examples/opencl/saxpy.c](../../examples/opencl/saxpy.c)：一个完整的主机程序，调用顺序就是 OpenCL 的标准流程。
- [runtime/device/include/simt_cl.h](../../runtime/device/include/simt_cl.h)：OpenCL C 比 C 多出来的东西全在这里。

## 1. 任务：向量加法

填 [vadd.cl](vadd.cl) 的 kernel 和 [host.c](host.c) 的三个 TODO。

```sh
make -C labs/lab2_opencl_c
labs/lab2_opencl_c/host            # 输出 "0 of 1000 elements wrong" 就对了
```

故意试几种错误，看运行时怎么反应（这些反应和真 GPU 驱动是一类的）：

1. kernel 里写一个语法错误 → `clBuildProgram` 失败，build log 里是编译器的原话。
2. `clSetKernelArg` 时把 `sizeof(cl_mem)` 写成 `sizeof(float)` → 返回哪个错误码？
3. 给 kernel 加一个 `int n` 参数，写 `int j = i / n;`（除数是变量）。看 build log 的提示，
   再看 `.dis` 里多出来的函数。换成 `i / 3`（除数是常量）提示就没了——编译器把它变成了什么指令？
4. kernel 里访问 `c[i + 100000000]`（越界）→ 运行时报告什么？报告里每个线程的 PC 对应 `.dis` 里的哪条指令？

## 2. 看编译器和驱动做了什么

```sh
SIMT_VERBOSE=1 labs/lab2_opencl_c/host
ls build/p4n16/programs/                       # 找到最新的 program-…/ 目录
```

读其中的 `program_gen.c`：这是为你的 kernel 生成的**发射器**。回答：

1. kernel 的三个指针参数是在哪里、被谁、什么时候从主机传到设备的？（`simt_launch.h`、`simtcl.c` 的
   `clSetKernelArg` 和 `clEnqueueNDRangeKernel`）
2. `get_global_id(0)` 编译成了什么指令？（看 `.dis`；答案在 `simt_cl.h` 的注释里）
3. `N = 1000` 不是 16 的倍数，最后一"波"只有 8 个工作项。多出来的线程怎么办？

## 3. 调度实验

不改程序，用环境变量换调度方式和线程数：

```sh
SIMT_VERBOSE=1 labs/lab2_opencl_c/host
SIMT_VERBOSE=1 SIMT_SCHEDULE=block labs/lab2_opencl_c/host
SIMT_VERBOSE=1 SIMT_THREADS=4 labs/lab2_opencl_c/host
```

**先预测** block 比 stride 快还是慢、慢多少，再量。解释原因（提示：每条 lane 访问的地址）。
`SIMT_THREADS=4` 时 threads/instruction 是多少？周期数是 16 线程时的几倍？为什么不是 4 倍？

## 4. 任务：点积（归约）

OpenCL 的 kernel 没有返回值，"把所有元素加起来"必须拆成：每个 work-group 出一个部分和，主机（或下一个 kernel）再加。
写三个版本的 kernel 和它们的主机程序（可以从 `host.c` 改）：

| 版本 | 做法 | 用到的东西 |
| --- | --- | --- |
| `dot_local` | 可移植写法：`__local` 暂存区 + 两次 `barrier` | `clSetKernelArg(k, i, 字节数, NULL)` 申请 local 内存；`local_work_size` = 设备线程数 |
| `dot_collective` | 用本核的硬件归约 `simt_reduce_add` | 一条指令 |
| `dot_strips` | 不同步：每个工作项负责一"条"数据（下标 g, g+G, g+2G, …），自己累加 | 全局尺寸 = 线程数 |

参考数据（N = 4096，p4n16）：

| 版本 | 周期 | warp 级指令数 |
| --- | --- | --- |
| `dot_local` | 83354 | 27717 |
| `dot_collective` | 28060 | 8003 |
| `dot_strips` | 7171 | 3687 |

问题：

1. `dot_local` 的第二个 `barrier` 是做什么用的？去掉它，结果会不会错？（会不会每次都错？）
2. 三个版本差了一个数量级。时间花在哪了？（`dot_local` 每波做了几次同步？每次同步等什么？）
3. `dot_strips` 最快，但它把"循环"从运行时搬回了 kernel 里。这样写的 kernel 换到真 GPU 上还合适吗？

参考解：[solution/](solution/)（`solution/host` 要带 kernel 路径：`labs/lab2_opencl_c/solution/host labs/lab2_opencl_c/solution/vadd.cl`）。

## 5. 选做：C++

[examples/opencl/matmul.cpp](../../examples/opencl/matmul.cpp) 用 C++ 写主机程序（同一套 C 接口，加一点 RAII）。
把你的点积主机程序改写成 C++，用 `std::vector` 和异常处理错误码。
