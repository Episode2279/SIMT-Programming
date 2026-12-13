"""OpenCL for Python on the SIMT device, with the interface of PyOpenCL.

    import numpy as np
    import simtlab.cl as cl

    ctx = cl.create_some_context()
    queue = cl.CommandQueue(ctx)
    x = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=x_np)
    y = cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=y_np)
    prg = cl.Program(ctx, source).build()
    prg.saxpy(queue, (n,), None, x, y, np.float32(2.5))
    cl.enqueue_copy(queue, y_np, y)

Replace the import by `import pyopencl as cl` and the same script drives a real GPU.

This module is a thin ctypes binding: every call below ends in the C runtime
runtime/host/simtcl.c -- the same "driver" a C or C++ host program links against.
Additions that PyOpenCL does not have are marked "simt extension".
"""
from __future__ import annotations

import ctypes
import json
import os
from ctypes import POINTER, byref, c_char_p, c_int32, c_size_t, c_uint32, c_uint64, c_void_p

import numpy as np

from . import build, config

# ---- the C library -------------------------------------------------------------------------

_cfg = config.load()
_lib_dir = build.device_dir(_cfg, trace=bool(os.environ.get("SIMT_TRACE")))
_lib = ctypes.CDLL(str(_lib_dir / "libsimtcl.so"))


def _declare(name, restype, *argtypes):
    function = getattr(_lib, name)
    function.restype = restype
    function.argtypes = list(argtypes)
    return function


_p = c_void_p
_err = POINTER(c_int32)
clGetPlatformIDs = _declare("clGetPlatformIDs", c_int32, c_uint32, POINTER(_p), POINTER(c_uint32))
clGetDeviceIDs = _declare("clGetDeviceIDs", c_int32, _p, c_uint64, c_uint32, POINTER(_p), POINTER(c_uint32))
clGetDeviceInfo = _declare("clGetDeviceInfo", c_int32, _p, c_uint32, c_size_t, _p, POINTER(c_size_t))
clCreateContext = _declare("clCreateContext", _p, _p, c_uint32, POINTER(_p), _p, _p, _err)
clReleaseContext = _declare("clReleaseContext", c_int32, _p)
clCreateCommandQueue = _declare("clCreateCommandQueue", _p, _p, _p, c_uint64, _err)
clReleaseCommandQueue = _declare("clReleaseCommandQueue", c_int32, _p)
clCreateBuffer = _declare("clCreateBuffer", _p, _p, c_uint64, c_size_t, _p, _err)
clReleaseMemObject = _declare("clReleaseMemObject", c_int32, _p)
clEnqueueReadBuffer = _declare("clEnqueueReadBuffer", c_int32, _p, _p, c_uint32, c_size_t, c_size_t, _p, c_uint32, _p, _p)
clEnqueueWriteBuffer = _declare("clEnqueueWriteBuffer", c_int32, _p, _p, c_uint32, c_size_t, c_size_t, _p, c_uint32, _p, _p)
clEnqueueCopyBuffer = _declare("clEnqueueCopyBuffer", c_int32, _p, _p, _p, c_size_t, c_size_t, c_size_t, c_uint32, _p, _p)
clCreateProgramWithSource = _declare("clCreateProgramWithSource", _p, _p, c_uint32, POINTER(c_char_p), _p, _err)
clBuildProgram = _declare("clBuildProgram", c_int32, _p, c_uint32, _p, c_char_p, _p, _p)
clGetProgramBuildInfo = _declare("clGetProgramBuildInfo", c_int32, _p, _p, c_uint32, c_size_t, _p, POINTER(c_size_t))
clReleaseProgram = _declare("clReleaseProgram", c_int32, _p)
clCreateKernel = _declare("clCreateKernel", _p, _p, c_char_p, _err)
clGetKernelInfo = _declare("clGetKernelInfo", c_int32, _p, c_uint32, c_size_t, _p, POINTER(c_size_t))
clSetKernelArg = _declare("clSetKernelArg", c_int32, _p, c_uint32, c_size_t, _p)
clReleaseKernel = _declare("clReleaseKernel", c_int32, _p)
clEnqueueNDRangeKernel = _declare("clEnqueueNDRangeKernel", c_int32, _p, _p, c_uint32, _p, POINTER(c_size_t),
                                  POINTER(c_size_t), c_uint32, _p, POINTER(_p))
clGetEventProfilingInfo = _declare("clGetEventProfilingInfo", c_int32, _p, c_uint32, c_size_t, _p, POINTER(c_size_t))
clReleaseEvent = _declare("clReleaseEvent", c_int32, _p)
clSimtGetLastStats = _declare("clSimtGetLastStats", c_char_p, _p)
clSimtGetLastError = _declare("clSimtGetLastError", c_char_p, _p)
clSimtSetOption = _declare("clSimtSetOption", c_int32, _p, c_char_p, c_char_p)
clSimtGetBufferAddress = _declare("clSimtGetBufferAddress", c_uint32, _p)
clSimtGetProgramDir = _declare("clSimtGetProgramDir", c_char_p, _p)

_ERRORS = {
    -1: "DEVICE_NOT_FOUND", -3: "COMPILER_NOT_AVAILABLE", -4: "MEM_OBJECT_ALLOCATION_FAILURE", -5: "OUT_OF_RESOURCES",
    -11: "BUILD_PROGRAM_FAILURE", -30: "INVALID_VALUE", -33: "INVALID_DEVICE", -34: "INVALID_CONTEXT",
    -37: "INVALID_HOST_PTR", -38: "INVALID_MEM_OBJECT", -44: "INVALID_PROGRAM", -45: "INVALID_PROGRAM_EXECUTABLE",
    -46: "INVALID_KERNEL_NAME", -48: "INVALID_KERNEL", -49: "INVALID_ARG_INDEX", -50: "INVALID_ARG_VALUE",
    -51: "INVALID_ARG_SIZE", -52: "INVALID_KERNEL_ARGS", -53: "INVALID_WORK_DIMENSION",
    -54: "INVALID_WORK_GROUP_SIZE", -56: "INVALID_GLOBAL_OFFSET", -61: "INVALID_BUFFER_SIZE",
    -63: "INVALID_GLOBAL_WORK_SIZE",
}


class Error(Exception):
    """An OpenCL call returned an error code (PyOpenCL: pyopencl.Error)."""

    def __init__(self, routine, code, detail=""):
        self.routine, self.code = routine, code
        name = _ERRORS.get(code, str(code))
        super().__init__(f"{routine} failed: {name}" + (f"\n{detail}" if detail else ""))


class RuntimeError(Error):  # noqa: A001 - the PyOpenCL name
    pass


def _check(routine, code, detail=""):
    if code != 0:
        raise Error(routine, code, detail)


class mem_flags:  # noqa: N801 - the PyOpenCL name
    READ_WRITE = 1 << 0
    WRITE_ONLY = 1 << 1
    READ_ONLY = 1 << 2
    USE_HOST_PTR = 1 << 3
    ALLOC_HOST_PTR = 1 << 4
    COPY_HOST_PTR = 1 << 5


class command_queue_properties:  # noqa: N801
    PROFILING_ENABLE = 1 << 1


# ---- platform, device, context ------------------------------------------------------------------

class Device:
    def __init__(self, handle):
        self._handle = handle

    def _string(self, parameter):
        size = c_size_t()
        clGetDeviceInfo(self._handle, parameter, 0, None, byref(size))
        text = ctypes.create_string_buffer(size.value)
        clGetDeviceInfo(self._handle, parameter, size, text, None)
        return text.value.decode()

    name = property(lambda self: self._string(0x102B))
    version = property(lambda self: self._string(0x102F))

    @property
    def max_work_group_size(self):
        value = c_size_t()
        clGetDeviceInfo(self._handle, 0x1004, ctypes.sizeof(value), byref(value), None)
        return value.value

    # simt extensions: the hardware configuration (config/<name>.json, resolved).
    hardware = property(lambda self: dict(_cfg))
    threads = property(lambda self: _cfg["threads"])
    lanes = property(lambda self: _cfg["lanes"])

    def __repr__(self):
        return f"<simtlab.cl.Device '{self.name}'>"


class Platform:
    name = "SIMT Lab"

    def get_devices(self):
        device, count = _p(), c_uint32()
        _check("clGetDeviceIDs", clGetDeviceIDs(None, 1 << 2, 1, byref(device), byref(count)))
        return [Device(device.value)]


def get_platforms():
    return [Platform()]


class Context:
    def __init__(self, devices=None):
        self.devices = devices or Platform().get_devices()
        handles = (_p * 1)(self.devices[0]._handle)
        error = c_int32()
        self._handle = clCreateContext(None, 1, handles, None, None, byref(error))
        _check("clCreateContext", error.value)

    def __del__(self):
        if getattr(self, "_handle", None):
            clReleaseContext(self._handle)


def create_some_context(interactive=None, answers=None):
    return Context()


class CommandQueue:
    def __init__(self, context, device=None, properties=0):
        self.context = context
        self.device = device or context.devices[0]
        error = c_int32()
        self._handle = clCreateCommandQueue(context._handle, self.device._handle, properties, byref(error))
        _check("clCreateCommandQueue", error.value)

    def finish(self):
        pass

    def flush(self):
        pass

    # ---- simt extensions -------------------------------------------------------------------
    @property
    def last_run(self) -> dict:
        """Statistics of the most recent kernel launch: cycles, issued instructions,
        memory transactions, ... (see docs/statistics.md)."""
        return json.loads(clSimtGetLastStats(self._handle).decode() or "{}")

    def set_options(self, **options):
        """threads=8, schedule="block"|"stride", max_cycles=..., verbose=1, trace="wave.vcd",
        issue_log="issues.txt" -- for all following launches."""
        for name, value in options.items():
            code = clSimtSetOption(self._handle, name.encode(), str(value).encode())
            if code:
                raise ValueError(f"invalid launch option {name}={value!r}")

    def __del__(self):
        if getattr(self, "_handle", None):
            clReleaseCommandQueue(self._handle)


# ---- buffers -----------------------------------------------------------------------------------

def _host_view(array):
    array = np.ascontiguousarray(array)
    return array, array.ctypes.data_as(_p), array.nbytes


class Buffer:
    def __init__(self, context, flags, size=0, hostbuf=None):
        self.context = context
        pointer = None
        if hostbuf is not None:
            self._keep, pointer, nbytes = _host_view(hostbuf)
            size = size or nbytes
            if not flags & (mem_flags.COPY_HOST_PTR | mem_flags.USE_HOST_PTR):
                raise ValueError("hostbuf given without COPY_HOST_PTR or USE_HOST_PTR")
        self.size = int(size)
        error = c_int32()
        self._handle = clCreateBuffer(context._handle, flags, self.size, pointer, byref(error))
        _check("clCreateBuffer", error.value, "the device heap is %d KiB" % ((_cfg["heap_end"] - _cfg["heap_start"]) // 1024))

    @property
    def address(self) -> int:
        """simt extension: where this buffer lives in device memory."""
        return clSimtGetBufferAddress(self._handle)

    def release(self):
        if self._handle:
            clReleaseMemObject(self._handle)
            self._handle = None

    def __del__(self):
        if getattr(self, "_handle", None):
            self.release()


def enqueue_copy(queue, dest, src, **kwargs):
    """Buffer -> numpy array (read back), numpy array -> Buffer (upload) or Buffer -> Buffer."""
    if isinstance(dest, Buffer) and isinstance(src, Buffer):
        size = kwargs.get("byte_count", min(dest.size, src.size))
        _check("clEnqueueCopyBuffer", clEnqueueCopyBuffer(queue._handle, src._handle, dest._handle, 0, 0, size, 0, None, None))
    elif isinstance(src, Buffer):
        if not isinstance(dest, np.ndarray) or not dest.flags["C_CONTIGUOUS"] or not dest.flags["WRITEABLE"]:
            raise TypeError("the destination must be a writable C-contiguous numpy array")
        _check("clEnqueueReadBuffer", clEnqueueReadBuffer(queue._handle, src._handle, 1, 0, min(dest.nbytes, src.size),
                                                          dest.ctypes.data_as(_p), 0, None, None))
    elif isinstance(dest, Buffer):
        keep, pointer, nbytes = _host_view(src)
        _check("clEnqueueWriteBuffer", clEnqueueWriteBuffer(queue._handle, dest._handle, 1, 0, min(nbytes, dest.size),
                                                            pointer, 0, None, None))
    else:
        raise TypeError("enqueue_copy needs at least one Buffer")
    return Event(None)


# ---- programs and kernels -------------------------------------------------------------------------

class Event:
    def __init__(self, handle):
        self._handle = handle

    def wait(self):
        return self

    @property
    def profile(self):
        """.start and .end in nanoseconds of simulated device time (cycles x 2 ns)."""
        values = {}
        for name, parameter in (("queued", 0x1280), ("submit", 0x1281), ("start", 0x1282), ("end", 0x1283)):
            value = c_uint64()
            if self._handle:
                clGetEventProfilingInfo(self._handle, parameter, 8, byref(value), None)
            values[name] = value.value
        return type("Profile", (), values)()

    def __del__(self):
        if getattr(self, "_handle", None):
            clReleaseEvent(self._handle)


class Kernel:
    def __init__(self, program, name):
        self.program, self.function_name = program, name
        error = c_int32()
        self._handle = clCreateKernel(program._handle, name.encode(), byref(error))
        _check("clCreateKernel", error.value, f"no kernel named '{name}' (have: {', '.join(program.kernel_names)})")
        self._kinds = program._kinds[name]
        self._scalar_dtypes = None
        self._keep = {}

    num_args = property(lambda self: len(self._kinds))

    def set_scalar_arg_dtypes(self, dtypes):
        self._scalar_dtypes = list(dtypes)

    def set_arg(self, index, value):
        kind = self._kinds[index] if index < len(self._kinds) else "?"
        if isinstance(value, Buffer):
            handle = _p(value._handle)
            self._keep[index] = value
            code = clSetKernelArg(self._handle, index, ctypes.sizeof(handle), byref(handle))
        elif isinstance(value, LocalMemory):
            code = clSetKernelArg(self._handle, index, value.size, None)
        elif value is None:
            handle = _p(None)
            code = clSetKernelArg(self._handle, index, ctypes.sizeof(handle), byref(handle))
        else:
            if self._scalar_dtypes and index < len(self._scalar_dtypes) and self._scalar_dtypes[index] is not None:
                value = np.dtype(self._scalar_dtypes[index]).type(value)
            elif not isinstance(value, np.generic):
                # A plain Python number: take the type from the kernel signature.  (PyOpenCL
                # would insist on np.float32(...)/np.int32(...) here; use them for portable scripts.)
                value = np.float32(value) if kind == "f" else np.int32(value) if kind == "i" else value
            if not isinstance(value, np.generic):
                raise TypeError(f"kernel {self.function_name}: argument {index} must be a Buffer or a numpy scalar")
            data = value.tobytes()
            code = clSetKernelArg(self._handle, index, len(data), data)
        _check("clSetKernelArg", code, f"kernel {self.function_name}, argument {index} ({value!r}); the kernel expects "
               f"{ {'p': 'a buffer', 'i': 'a 32-bit integer', 'f': 'a float32'}.get(kind, 'fewer arguments') }")

    def set_args(self, *args):
        if len(args) != len(self._kinds):
            raise TypeError(f"kernel {self.function_name} takes {len(self._kinds)} arguments, {len(args)} given")
        for index, value in enumerate(args):
            self.set_arg(index, value)

    def __call__(self, queue, global_size, local_size, *args, **kwargs):
        self.set_args(*args)
        return enqueue_nd_range_kernel(queue, self, global_size, local_size)

    def __del__(self):
        if getattr(self, "_handle", None):
            clReleaseKernel(self._handle)


class LocalMemory:
    """An argument for a __local pointer: `size` bytes of scratch memory for one launch."""

    def __init__(self, size):
        self.size = int(size)


def enqueue_nd_range_kernel(queue, kernel, global_work_size, local_work_size, global_work_offset=None, wait_for=None):
    if isinstance(global_work_size, (int, np.integer)):
        global_work_size = (global_work_size,)
    dims = len(global_work_size)
    sizes = (c_size_t * dims)(*[int(g) for g in global_work_size])
    local = (c_size_t * dims)(*[int(l) for l in local_work_size]) if local_work_size is not None else None
    event = _p()
    code = clEnqueueNDRangeKernel(queue._handle, kernel._handle, dims, None, sizes, local, 0, None, byref(event))
    _check("clEnqueueNDRangeKernel", code, clSimtGetLastError(queue._handle).decode() if code == -5 else
           "local_work_size must be None or (number of participating threads, 1, ...)" if code == -54 else "")
    return Event(event.value)


class Program:
    def __init__(self, context, source):
        self.context, self.source = context, source
        strings = (c_char_p * 1)(source.encode())
        error = c_int32()
        self._handle = clCreateProgramWithSource(context._handle, 1, strings, None, byref(error))
        _check("clCreateProgramWithSource", error.value)
        self._kinds, self._kernels, self.build_log = {}, {}, ""

    def build(self, options=None, devices=None, cache_dir=None):
        if isinstance(options, (list, tuple)):
            options = " ".join(options)
        code = clBuildProgram(self._handle, 0, None, (options or "").encode(), None, None)
        size = c_size_t()
        clGetProgramBuildInfo(self._handle, None, 0x1183, 0, None, byref(size))
        text = ctypes.create_string_buffer(size.value)
        clGetProgramBuildInfo(self._handle, None, 0x1183, size, text, None)
        self.build_log = text.value.decode()
        if code:
            raise RuntimeError("clBuildProgram", code, self.build_log)
        if self.build_log.strip() and os.environ.get("SIMT_QUIET") is None:
            print(self.build_log.rstrip())
        with open(os.path.join(self.build_dir, "kernels.json")) as stream:
            for kernel in json.load(stream):
                self._kinds[kernel["name"]] = "".join(arg["kind"] for arg in kernel["args"])
        return self

    @property
    def kernel_names(self):
        return list(self._kinds)

    @property
    def build_dir(self) -> str:
        """simt extension: the directory with the ELF, the disassembly (.dis) and the
        generated launcher code (_gen.c) of this program."""
        return clSimtGetProgramDir(self._handle).decode()

    def all_kernels(self):
        return [getattr(self, name) for name in self._kinds]

    def __getattr__(self, name):
        if name.startswith("_") or name not in self.__dict__.get("_kinds", {}):
            raise AttributeError(name)
        if name not in self._kernels:
            self._kernels[name] = Kernel(self, name)
        return self._kernels[name]

    def __del__(self):
        if getattr(self, "_handle", None):
            clReleaseProgram(self._handle)


# ---- small conveniences (simt extensions) -------------------------------------------------------

def to_device(queue_or_context, array, flags=mem_flags.READ_WRITE) -> Buffer:
    """A device buffer holding a copy of a numpy array."""
    context = queue_or_context.context if isinstance(queue_or_context, CommandQueue) else queue_or_context
    return Buffer(context, flags | mem_flags.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(array))


def from_device(queue, buffer, dtype, shape) -> np.ndarray:
    """A numpy array with the contents of a device buffer."""
    array = np.empty(shape, dtype=dtype)
    enqueue_copy(queue, array, buffer)
    return array
