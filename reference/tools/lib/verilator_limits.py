"""Verilator elaboration limits that some legal configurations exceed.

Verilator reports a replication wider than --replication-limit (default 8,192 bits) as a WIDTHCONCAT
warning. The GPU operand collector (rtl-common/rf/CommonRfOperandCollector.sv) clears its operand
buffer values_q, SLOTS x ITEMS x 32 bits with ITEMS = 3 sources x 4 lanes x WARP_SLICES, with one
replicated constant. With WARP_SLICES 4 and 6 or more slots that is above the default limit
(6 x 48 x 32 = 9,216 bits). The RTL is legal and the simulation builds (-Wno-fatal) are unaffected;
builds that treat warnings as errors (directed checks, lint) raise the limit for exactly these
configurations and keep their command lines unchanged otherwise.
"""
DEFAULT_REPLICATION_LIMIT = 8192
GPU_LANES_PER_PARTITION = 4
GPU_COLLECT_SOURCES = 3


def gpu_collector_replication_bits(slots, beats, lanes=GPU_LANES_PER_PARTITION):
    """Width of the GPU collector's operand-buffer reset: slots x 3 sources x lanes x beats x 32 bits."""
    return int(slots) * GPU_COLLECT_SOURCES * int(lanes) * max(1, int(beats)) * 32


def replication_args(bits):
    """Verilator arguments for a replication of the given width: none up to the default limit."""
    return ["--replication-limit", str(int(bits))] if int(bits) > DEFAULT_REPLICATION_LIMIT else []


def gpu_collector_replication_args(slots, beats, lanes=GPU_LANES_PER_PARTITION):
    """--replication-limit for a GPU build with this collector depth and WARP_SLICES, if it needs one."""
    return replication_args(gpu_collector_replication_bits(slots, beats, lanes))
