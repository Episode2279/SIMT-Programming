"""Official-framework configuration at the task count N for the software stack.

The selected experiment of experiment.json (--experiment, else the active one)
gives the hardware; its single N (8, 16 or 32) fixes model directories, thread
counts and RVV LMUL.
"""
from pathlib import Path

from tools.lib.fp_resources import rvv_fp64_lmul
from tools.workflows import run_official_hpc_rtl as official

# Frozen model roots per (P, N); --model-root overrides.
def configuration(path, experiment=None):
    return official.configuration(path, experiment)


point = official.point


def threads(core, hardware):
    """Hardware thread contexts in the image layout: RVV has one control hart."""
    return 1 if core == "rvv" else hardware["task_counts"][0]


def model_dir(root, core, hardware):
    return Path(root)/f"{core}-{point(hardware)}"


def rvv_vlen(hardware):
    """RVV VLEN of the RTL configuration: 32 bits per physical lane."""
    return 32*hardware["physical_lanes"]


def rvv_lmul(hardware):
    """e64 register group for N doubles at VLEN = 32P (P8: N8 -> 2, N16 -> 4, N32 -> 8)."""
    return rvv_fp64_lmul(hardware["task_counts"][0], hardware["physical_lanes"])


def point_defines(core, hardware):
    """Build defines fixed by (P, N), not tuned: RVV VLEN and software LMUL."""
    return [f"DLP_RVV_VLEN={rvv_vlen(hardware)}", f"DLP_RVV_LMUL={rvv_lmul(hardware)}"] if core == "rvv" else []
