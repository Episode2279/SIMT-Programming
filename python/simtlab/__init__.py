"""simtlab: host-side tools of the SIMT teaching project.

    simtlab.config   hardware configurations (config/*.json) and the memory map
    simtlab.build    Verilator device build, firmware, OpenCL C / C -> program image
    simtlab.isa      audit of the instructions a program contains
    simtlab.cl       OpenCL host API for Python (pyopencl-like; needs numpy)
    simtlab.nn       a tiny neural-network graph compiler on top of simtlab.cl
"""
