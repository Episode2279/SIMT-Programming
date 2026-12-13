# 统计量的含义

每次运行（`toolchain/simt run --stats`、`queue.last_run`、`clSimtGetLastStats`）给出一个 JSON 对象。
统计区间（ROI）：OpenCL 发射是 kernel 发射器的执行区间；裸机程序是 `simt_roi_begin()` 到 `simt_roi_end()`，
没调用过就是整个运行。

| 字段 | 含义 |
| --- | --- |
| `status` | `ok`、`timeout`（到周期上限）、`halted`（所有线程停机但没写 tohost）、`stalled`（长时间没有指令发射：死锁）、`fatal`（RTL 断言） |
| `cycles` | 从复位释放到结束的时钟周期数 |
| `roi_cycles` | 统计区间的周期数；`roi_marked` 表示程序是否自己标了区间 |
| `threads` `lanes` `threads_per_warp` | 硬件配置 |
| `instructions` | 区间内发射的 **warp 级**指令数：一条指令被一个 warp（的若干线程）执行算一次 |
| `thread_instructions` | **线程级**指令数：上面每次发射实际执行它的线程数之和 |
| `issue_hist` | `issue_hist[k]` = 恰好由 k 个线程执行的发射次数 |
| `partial_issues` | 执行线程数少于一个 warp 的发射次数（发散、尾部、线程已停机） |
| `yields` | 一条指令只执行了部分 slice 就让出的次数 |
| `request_groups` | LSU 接受的访存请求组数（一组 = 一个 slice 的一条 load/store） |
| `lane_accesses` | 这些请求组里的 lane 访问总数 |
| `read_transactions` `write_transactions` | 实际发到主存的**行**读/写事务数（一行 = 4×lane 数 字节）。同一行上的多个 lane 访问合并成一次事务 |
| `queue_entry_cycles` `backend_busy_cycles` `response_blocked_cycles` | LSU 队列占用、忙、响应被阻塞的周期累计 |

最常用的两个派生量：

- **threads/instruction = `thread_instructions / instructions`**。等于 `threads_per_warp` 说明所有线程始终
  走同一条路；越小说明发散越严重（或者参与的线程本来就少）。
- **每次 lane 访问的事务数 = `(read_transactions + write_transactions) / lane_accesses`**。
  相邻线程访问相邻地址时接近 1/4（四条 lane 一行）；各访各的行时接近 1。

`toolchain/simt trace prog.c` 把发射日志和反汇编对在一起逐条打印（周期、warp、PC、哪些线程、指令），
是理解上面这些数字最直接的办法。`LSU` 计数器的精确定义在
[rtl/rtl-common/measure/counter_sets.hpp](../rtl/rtl-common/measure/counter_sets.hpp)。
