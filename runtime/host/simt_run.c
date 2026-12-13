/* simt-run: load a program image into the SIMT device and run it.
 *
 *     simt-run prog.simt [--max-cycles N] [--stats] [--trace wave.vcd] [--issues issues.txt]
 *                        [--dump ADDR WORDS]
 *
 * Exit status: the program's exit code (thread 0's return value) when it ended normally,
 * 124 timeout, 125 halted/stalled, 126 RTL assertion.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "simt_device.h"
#include "simt_image.h"

int main(int argc, char **argv) {
    const char *manifest = NULL, *trace = NULL, *issues = NULL;
    unsigned long long max_cycles = 0;
    unsigned dump_addr = 0, dump_words = 0;
    int stats = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--max-cycles") && i + 1 < argc) max_cycles = strtoull(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--stats")) stats = 1;
        else if (!strcmp(argv[i], "--trace") && i + 1 < argc) trace = argv[++i];
        else if (!strcmp(argv[i], "--issues") && i + 1 < argc) issues = argv[++i];
        else if (!strcmp(argv[i], "--dump") && i + 2 < argc) {
            dump_addr = (unsigned)strtoul(argv[++i], NULL, 0);
            dump_words = (unsigned)strtoul(argv[++i], NULL, 0);
        } else if (argv[i][0] != '-' && !manifest) manifest = argv[i];
        else { fprintf(stderr, "usage: simt-run prog.simt [--max-cycles N] [--stats] [--trace f.vcd] [--issues f] [--dump ADDR WORDS]\n"); return 2; }
    }
    if (!manifest) { fprintf(stderr, "simt-run: no image given\n"); return 2; }

    const simt_info *info = simt_dev_info();
    simt_image image;
    char error[512];
    if (simt_image_load(manifest, &image, error, sizeof error)) { fprintf(stderr, "simt-run: %s\n", error); return 2; }
    if (strcmp(image.config, info->config)) {
        fprintf(stderr, "simt-run: image was built for configuration '%s', this device is '%s'\n", image.config, info->config);
        return 2;
    }
    simt_device *device = simt_dev_open();
    simt_image_install(device, &image);
    if (trace && simt_dev_trace(device, trace)) {
        fprintf(stderr, "simt-run: this device was built without waveform support (rebuild: make device TRACE=1)\n");
        return 2;
    }
    if (issues) simt_dev_issue_log(device, issues);

    simt_result result;
    int status = simt_dev_run(device, max_cycles, &result);
    fputs(simt_dev_console(device), stdout);
    fflush(stdout);
    double lanes = result.instructions ? (double)result.thread_instructions / (double)result.instructions : 0.0;
    if (status == SIMT_RUN_OK)
        fprintf(stderr, "[simt] exit=%u cycles=%llu roi_cycles=%llu warp_instructions=%llu threads/instruction=%.2f\n",
                result.tohost >> 1, (unsigned long long)result.cycles, (unsigned long long)result.roi_cycles,
                (unsigned long long)result.instructions, lanes);
    else
        fprintf(stderr, "[simt] FAILED after %llu cycles: %s", (unsigned long long)result.cycles, simt_dev_error(device));
    if (stats) printf("%s\n", simt_dev_stats_json(device));
    for (unsigned i = 0; i < dump_words; ++i) {
        uint32_t word = 0;
        simt_dev_read(device, dump_addr + 4 * i, &word, 4);
        printf("%08x: %08x\n", dump_addr + 4 * i, word);
    }
    int code = status == SIMT_RUN_OK ? (int)(result.tohost >> 1) & 0x7f
             : status == SIMT_RUN_TIMEOUT ? 124 : status == SIMT_RUN_FATAL ? 126 : 125;
    simt_dev_close(device);
    simt_image_free(&image);
    return code;
}
