# lab3：Python 主机

目标：用 Python（PyOpenCL 风格的接口）驱动同一个设备，做一个二维问题，并第一次遇到
"性能取决于数据"的 kernel。需要 `make py-env`。

先读 [examples/python/saxpy.py](../../examples/python/saxpy.py)。`simtlab.cl` 的接口故意和 PyOpenCL 一样；
它底下调用的就是 lab2 里那个 C 运行时。

## 1. 热身

```sh
toolchain/simtpy examples/python/saxpy.py
```

在交互式解释器里（`toolchain/simtpy`）试：

```python
import numpy as np, simtlab.cl as cl
ctx = cl.create_some_context(); queue = cl.CommandQueue(ctx)
buf = cl.to_device(queue, np.arange(8, dtype=np.float32))
hex(buf.address)                 # 缓冲区在设备内存里的地址
prg = cl.Program(ctx, "__kernel void twice(__global float *v) { v[get_global_id(0)] *= 2; }").build()
prg.twice(queue, (8,), None, buf)
cl.from_device(queue, buf, np.float32, 8)
queue.last_run                   # 这次发射的全部统计
prg.build_dir                    # ELF、反汇编、生成的发射器都在这
```

## 2. 任务：Mandelbrot 集

填 [mandelbrot.py](mandelbrot.py) 的三个 TODO：kernel 的循环、二维发射、读回结果。

```sh
toolchain/simtpy labs/lab3_python/mandelbrot.py
```

脚本会把设备算出的迭代次数和 numpy 参考逐像素比较，然后画字符画。要求**完全一致**，所以：

- kernel 里的算术要和 `reference()` 一步一步对应；
- 第一次构建用 `-ffp-contract=off`（脚本已经写好）。原因见下面的问题 3。

## 3. 观察

参考数据（64×32 像素，最多 32 次迭代，p4n16）：

| | 周期 | 每条指令的线程数（满 8） |
| --- | --- | --- |
| stride 调度 | 175461 | 6.59 |
| block 调度 | 253680 | 4.52 |
| stride，允许 FMA 融合 | 152313 | 6.60 |

问题：

1. 这个 kernel 的每条指令平均只有 6.6 个线程在执行，而 saxpy 是 7.5 以上。少掉的线程在干什么？
2. 为什么 block 调度下这个数字掉到 4.5？（同一个 warp 的 8 个线程拿到的像素在图上是什么位置关系？
   它们需要的迭代次数像不像？）注意这和 lab2 里 block 变慢的原因**不是同一个**——那里是访存，这里是什么？
3. 默认的 `-ffp-contract=fast` 把 `zr*zr - zi*zi + cr` 里的乘加合成一条 `fmadd.s`，少一次舍入。
   快了 13%，但数值不再和 numpy 逐位相同。脚本最后一行统计有多少像素的迭代次数因此改变
   （这个分辨率下可能是 0；把 `MAX_ITER` 调到 200、把窗口缩到集合边界附近再看）。
   一个"结果对不对"的检查应该怎么写，才能既不放过错误、又不被这种差异误伤？
4. 把 `MAX_ITER` 改成 8 和 128，threads/instruction 怎么变？解释趋势。

## 4. 选做

- 画一张图：横轴线程数（`queue.set_options(threads=…)`，1、2、4、8、16），纵轴周期数，stride 和 block 各一条线。
- 写一个 3×3 均值滤波 kernel（二维范围，边界像素要特殊处理）。边界判断会造成发散：
  比较"在 kernel 里判断边界"和"主机先把图像补一圈 0"两种做法的周期数和 threads/instruction。
- 把脚本顶部的 `import simtlab.cl as cl` 换成 `import pyopencl as cl`，在有 OpenCL 的机器上跑同一个脚本，
  需要改哪些地方？（`queue.last_run`、`queue.set_options` 是本项目的扩展。）

参考解：[solution/mandelbrot.py](solution/mandelbrot.py)。
