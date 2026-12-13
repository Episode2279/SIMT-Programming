/* The SIMT device as the host sees it: a cycle-accurate RTL model (Verilator) of the core
 * plus its main memory.  This is the lowest software layer of the project; the OpenCL
 * runtime (runtime/host) and the Python package (python/simtlab) are built on these calls.
 *
 * The model is the RTL in rtl/ -- every cycle reported here is a clock edge of that RTL.
 */
#ifndef SIMT_DEVICE_H
#define SIMT_DEVICE_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct simt_device simt_device;

/* Hardware facts of the built configuration (config/<name>.json, resolved by simtlab/config.py). */
typedef struct {
    const char *config;        /* configuration name */
    uint32_t lanes;            /* physical execution lanes (4 per partition) */
    uint32_t partitions;
    uint32_t threads;          /* resident hardware threads (mhartid 0..threads-1) */
    uint32_t threads_per_warp;
    uint32_t mem_latency;      /* main-memory latency in cycles */
    uint32_t main_bytes;       /* size of the main memory */
    uint32_t data_base;        /* start of the data region */
    uint32_t heap_start, heap_end;
    uint32_t stack_top, stack_bytes;
    uint32_t tohost, uart, mark, cycle;   /* MMIO word addresses */
    int has_trace;             /* built with waveform support */
    const char *config_path;   /* the configuration file the device was built from */
} simt_info;

enum {
    SIMT_RUN_OK = 0,           /* the program wrote tohost */
    SIMT_RUN_TIMEOUT = 1,      /* max_cycles reached */
    SIMT_RUN_HALTED = 2,       /* every thread halted (ebreak / illegal instruction) without tohost */
    SIMT_RUN_STALLED = 3,      /* no instruction issued for a long time (deadlock) */
    SIMT_RUN_FATAL = 4         /* an RTL assertion fired ($fatal / $stop) */
};

typedef struct {
    int status;                /* SIMT_RUN_* */
    uint32_t tohost;           /* value the program wrote to tohost */
    uint64_t cycles;           /* clock cycles from reset release to the end of the run */
    uint64_t roi_cycles;       /* cycles between mark 1 and mark 2 (the whole run if never marked) */
    uint64_t instructions;     /* warp-level instructions issued in the region of interest */
    uint64_t thread_instructions; /* thread-level instructions (sum of active lanes over the issues) */
} simt_result;

simt_device *simt_dev_open(void);
void simt_dev_close(simt_device *dev);
const simt_info *simt_dev_info(void);

/* Main memory access from the host (while the device is not running).  Return 0 on success. */
int simt_dev_write(simt_device *dev, uint32_t addr, const void *src, uint32_t bytes);
int simt_dev_read(simt_device *dev, uint32_t addr, void *dst, uint32_t bytes);
int simt_dev_fill(simt_device *dev, uint32_t addr, uint8_t value, uint32_t bytes);

/* Reset the core and clock it until the program ends.  Every thread starts at PC 0.
 * max_cycles 0 selects the default limit (5 million cycles). */
int simt_dev_run(simt_device *dev, uint64_t max_cycles, simt_result *result);

/* Text the last run wrote to the UART word; statistics of the last run as one JSON object;
 * a human-readable description of the last failure (thread PCs, assertion message). */
const char *simt_dev_console(simt_device *dev);
const char *simt_dev_stats_json(simt_device *dev);
const char *simt_dev_error(simt_device *dev);

/* Waveform (VCD) of the next run; needs a trace build (make device TRACE=1).  NULL disables. */
int simt_dev_trace(simt_device *dev, const char *vcd_path);
/* One line per issued warp instruction of the next run: cycle partition warp pc lane-mask kind. */
int simt_dev_issue_log(simt_device *dev, const char *path);

#ifdef __cplusplus
}
#endif
#endif
