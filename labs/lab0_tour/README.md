# lab0：认路

目标：把整个栈从上到下摸一遍，知道每一层在哪个目录、怎么看它的输入输出。不用写代码。

## 1. 构建设备

```sh
make info          # 默认配置 p4n16：4 条 lane，16 个线程 = 2 个 warp × 8
make device
```

`make device` 做了两件事：

1. Verilator 读 `rtl/filelist.f` 里的 SystemVerilog，生成 C++ 模型，和 `device/simt_device.cpp`、
   `runtime/host/*.c` 一起链接成 `build/p4n16/libsimtcl.so`（设备 + OpenCL 驱动）和 `build/p4n16/simt-run`。
2. 用 RISC-V 交叉编译器编译固件（`runtime/device/`）到 `build/p4n16/firmware/`，并生成链接脚本。

打开 `build/p4n16/firmware/link_bare.ld`，对照 `make info` 的地址映射看一遍。

## 2. 第一个程序

```sh
toolchain/simt run examples/bare/hello.c --stats
```

读 [examples/bare/hello.c](../../examples/bare/hello.c)（20 行）和
[runtime/device/crt0.S](../../runtime/device/crt0.S)（约 30 行）。回答：

1. `main` 被调用了几次？每次的参数是什么？是谁调用的？
2. 为什么只有线程 0 打印？如果去掉 `if (tid != 0) return 0;` 会打印出什么？先猜，再试。
   （提示：看 `simt.h` 里 `simt_putc` 上面的注释。）
3. 程序是怎么"结束"的？在 `crt0.S` 里找到那条指令，在 `device/simt_device.cpp` 里找到 harness 发现它的地方。
4. `--stats` 的输出里 `instructions` 和 `thread_instructions` 差多少？为什么这个程序的
   threads/instruction 只有 1 点几？（[docs/statistics.md](../../docs/statistics.md)）

## 3. 看见 SIMT

```sh
toolchain/simt trace examples/bare/threads.S --limit 60
```

每一行是一条被发射的指令：周期、warp、PC、哪些线程执行了它（`#`）、指令本身。
[threads.S](../../examples/bare/threads.S) 只有 7 条指令，前后是 `crt0`。观察：

1. 两个 warp（0 和 1）是怎么交替的？同一条指令两个 warp 各发射一次，中间隔几拍？为什么是这个数？
   （一个 warp 8 个线程，4 条 lane。）
2. 找到 `bne t0,zero,…` 之后的部分：线程 0 和其余线程从这里走上了不同的路。轨迹里怎么体现？
3. `ebreak` 之后那些线程去哪了？线程 0 在 `.insn 4, 0x000b`（barrier）那里等了多久？

再看一遍 C 版本，注意编译器生成的代码和手写汇编的差别：

```sh
toolchain/simt trace examples/bare/hello.c --limit 60
```

## 4. 往上看一眼

```sh
make examples
SIMT_VERBOSE=1 build/p4n16/examples/saxpy          # C 主机 + OpenCL kernel
toolchain/simtpy examples/python/saxpy.py           # 同一个 kernel，从 Python 发射（需要 make py-env）
```

然后去构建缓存里看编译器为这个 kernel 生成了什么：

```sh
ls build/p4n16/programs/
```

找到 `program-…/` 目录，读 `program_gen.c`（kernel 的发射器）和 `program.dis` 里
`__simt_launch1d_saxpy` 的循环体。数一数循环里有几条指令，其中几条访存。

## 5. 地图

读 [docs/architecture.md](../../docs/architecture.md) 的第 6 节"一次发射的全过程"，
把里面提到的每个文件都打开看一眼（不用细读）。做完你应该能回答：

- 主机和设备之间传递的唯一一个数据结构是什么？定义在哪？
- `clBuildProgram` 被调用时，哪个程序被启动了？
- 周期数是谁数的？
