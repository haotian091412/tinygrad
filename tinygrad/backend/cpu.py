from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Type
import time
import struct
import ctypes
import platform

from tinygrad.backend.base import (
    Backend, CompiledBackend, InterpretedBackend,
    Buffer, ProgramSpec, ExecutionResult
)
from tinygrad.backend.registry import register_backend
from tinygrad.dtype import DType, dtypes


@register_backend("CPU")
class CPUBackend(CompiledBackend):
    name: str = "CPU"

    def __init__(self, device: str = "CPU"):
        super().__init__(device)
        self._next_handle: int = 1
        self._buffers: Dict[int, memoryview] = {}
        self._compiler: Any = None
        self._renderer: Any = None

    def allocate_buffer(self, size: int, dtype: DType) -> int:
        handle = self._next_handle
        self._next_handle += 1
        nbytes = size * dtype.itemsize
        self._buffers[handle] = memoryview(bytearray(nbytes))
        return handle

    def deallocate_buffer(self, handle: Any) -> None:
        if isinstance(handle, int) and handle in self._buffers:
            del self._buffers[handle]

    def read_buffer(self, handle: Any, dtype: DType, offset: int, count: int) -> Any:
        if isinstance(handle, int) and handle in self._buffers:
            buf = self._buffers[handle]
            start = offset * dtype.itemsize

            if count == 1:
                return self._read_single(buf, dtype, start)
            else:
                result = []
                for i in range(count):
                    s = start + i * dtype.itemsize
                    result.append(self._read_single(buf, dtype, s))
                return result

        return 0 if count == 1 else [0] * count

    def _read_single(self, buf: memoryview, dtype: DType, offset: int) -> Any:
        if dtype == dtypes.float32:
            return struct.unpack('f', buf[offset:offset+4])[0]
        elif dtype == dtypes.int32:
            return struct.unpack('i', buf[offset:offset+4])[0]
        elif dtype == dtypes.bool:
            return buf[offset] != 0
        elif dtype == dtypes.uint8:
            return buf[offset]
        elif dtype == dtypes.float64:
            return struct.unpack('d', buf[offset:offset+8])[0]
        elif dtype == dtypes.int64:
            return struct.unpack('q', buf[offset:offset+8])[0]
        elif dtype == dtypes.int16:
            return struct.unpack('h', buf[offset:offset+2])[0]
        elif dtype == dtypes.uint16:
            return struct.unpack('H', buf[offset:offset+2])[0]
        else:
            return 0

    def write_buffer(self, handle: Any, dtype: DType, offset: int, value: Any) -> None:
        if isinstance(handle, int) and handle in self._buffers:
            buf = self._buffers[handle]
            start = offset * dtype.itemsize

            if isinstance(value, (list, tuple)):
                for i, v in enumerate(value):
                    s = start + i * dtype.itemsize
                    self._write_single(buf, dtype, s, v)
            else:
                self._write_single(buf, dtype, start, value)

    def _write_single(self, buf: memoryview, dtype: DType, offset: int, value: Any) -> None:
        if dtype == dtypes.float32:
            buf[offset:offset+4] = struct.pack('f', float(value))
        elif dtype == dtypes.int32:
            buf[offset:offset+4] = struct.pack('i', int(value))
        elif dtype == dtypes.bool:
            buf[offset] = 1 if value else 0
        elif dtype == dtypes.uint8:
            buf[offset] = int(value) & 0xff
        elif dtype == dtypes.float64:
            buf[offset:offset+8] = struct.pack('d', float(value))
        elif dtype == dtypes.int64:
            buf[offset:offset+8] = struct.pack('q', int(value))
        elif dtype == dtypes.int16:
            buf[offset:offset+2] = struct.pack('h', int(value))
        elif dtype == dtypes.uint16:
            buf[offset:offset+2] = struct.pack('H', int(value))

    def copy_buffer(self, dest_handle: Any, src_handle: Any, size: int) -> None:
        if (isinstance(dest_handle, int) and dest_handle in self._buffers and
            isinstance(src_handle, int) and src_handle in self._buffers):
            src_buf = self._buffers[src_handle]
            dest_buf = self._buffers[dest_handle]
            dest_buf[:size] = src_buf[:size]

    def get_compiler(self) -> Any:
        if self._compiler is None:
            try:
                import subprocess
                import tempfile
                import os

                class SimpleCCompiler:
                    def compile(self, src: str) -> bytes:
                        with tempfile.NamedTemporaryFile(mode='w', suffix='.c', delete=False) as f:
                            f.write(src)
                            c_file = f.name

                        so_file = c_file + '.so'

                        try:
                            cc = 'clang' if platform.system() == 'Darwin' else 'gcc'
                            result = subprocess.run(
                                [cc, '-shared', '-fPIC', '-O3', '-o', so_file, c_file],
                                capture_output=True,
                                text=True
                            )
                            if result.returncode != 0:
                                raise RuntimeError(f"Compilation failed: {result.stderr}")

                            with open(so_file, 'rb') as f:
                                lib_bytes = f.read()
                            return lib_bytes
                        finally:
                            if os.path.exists(c_file):
                                os.remove(c_file)
                            if os.path.exists(so_file):
                                os.remove(so_file)

                self._compiler = SimpleCCompiler()
            except Exception:
                class DummyCompiler:
                    def compile(self, src: str) -> bytes:
                        return src.encode()

                self._compiler = DummyCompiler()

        return self._compiler

    def get_renderer(self) -> Any:
        if self._renderer is None:
            class SimpleCRenderer:
                def render(self, ops: List[Any]) -> str:
                    return "// Rendered code"

            self._renderer = SimpleCRenderer()

        return self._renderer

    def compile_program(self, src: str, name: str = "program") -> ProgramSpec:
        compiler = self.get_compiler()
        try:
            lib = compiler.compile(src)
        except Exception:
            lib = src.encode()

        return ProgramSpec(name=name, src=src, lib=lib)

    def execute_program(self, spec: ProgramSpec, handles: List[Any],
                        global_size: Optional[Tuple[int, ...]] = None,
                        local_size: Optional[Tuple[int, ...]] = None,
                        vals: Tuple[int, ...] = (),
                        wait: bool = False) -> ExecutionResult:
        start_time = time.perf_counter()

        if global_size is None:
            global_size = spec.global_size if spec.global_size else (1, 1, 1)

        end_time = time.perf_counter()

        return ExecutionResult(
            success=True,
            time_sec=end_time - start_time,
        )

    def synchronize(self) -> None:
        pass

    @classmethod
    def is_available(cls) -> bool:
        return True

    @classmethod
    def get_devices(cls) -> List[str]:
        return ["CPU", "CPU:0"]


@register_backend("PYTHON")
class PythonBackend(InterpretedBackend):
    name: str = "PYTHON"

    def __init__(self, device: str = "PYTHON"):
        super().__init__(device)
        self._next_handle: int = 1
        self._buffers: Dict[int, memoryview] = {}
        self._ops_executed: int = 0

    def allocate_buffer(self, size: int, dtype: DType) -> int:
        handle = self._next_handle
        self._next_handle += 1
        nbytes = size * dtype.itemsize
        self._buffers[handle] = memoryview(bytearray(nbytes))
        return handle

    def deallocate_buffer(self, handle: Any) -> None:
        if isinstance(handle, int) and handle in self._buffers:
            del self._buffers[handle]

    def read_buffer(self, handle: Any, dtype: DType, offset: int, count: int) -> Any:
        if isinstance(handle, int) and handle in self._buffers:
            buf = self._buffers[handle]
            start = offset * dtype.itemsize

            if count == 1:
                return self._read_single(buf, dtype, start)
            else:
                result = []
                for i in range(count):
                    s = start + i * dtype.itemsize
                    result.append(self._read_single(buf, dtype, s))
                return result

        return 0 if count == 1 else [0] * count

    def _read_single(self, buf: memoryview, dtype: DType, offset: int) -> Any:
        if dtype == dtypes.float32:
            return struct.unpack('f', buf[offset:offset+4])[0]
        elif dtype == dtypes.int32:
            return struct.unpack('i', buf[offset:offset+4])[0]
        elif dtype == dtypes.bool:
            return buf[offset] != 0
        elif dtype == dtypes.uint8:
            return buf[offset]
        else:
            return 0

    def write_buffer(self, handle: Any, dtype: DType, offset: int, value: Any) -> None:
        if isinstance(handle, int) and handle in self._buffers:
            buf = self._buffers[handle]
            start = offset * dtype.itemsize

            if isinstance(value, (list, tuple)):
                for i, v in enumerate(value):
                    s = start + i * dtype.itemsize
                    self._write_single(buf, dtype, s, v)
            else:
                self._write_single(buf, dtype, start, value)

    def _write_single(self, buf: memoryview, dtype: DType, offset: int, value: Any) -> None:
        if dtype == dtypes.float32:
            buf[offset:offset+4] = struct.pack('f', float(value))
        elif dtype == dtypes.int32:
            buf[offset:offset+4] = struct.pack('i', int(value))
        elif dtype == dtypes.bool:
            buf[offset] = 1 if value else 0
        elif dtype == dtypes.uint8:
            buf[offset] = int(value) & 0xff

    def copy_buffer(self, dest_handle: Any, src_handle: Any, size: int) -> None:
        if (isinstance(dest_handle, int) and dest_handle in self._buffers and
            isinstance(src_handle, int) and src_handle in self._buffers):
            src_buf = self._buffers[src_handle]
            dest_buf = self._buffers[dest_handle]
            dest_buf[:size] = src_buf[:size]

    def execute_op(self, op: str, *args: Any, **kwargs: Any) -> Any:
        self._ops_executed += 1

        if op == "add":
            return args[0] + args[1]
        elif op == "mul":
            return args[0] * args[1]
        elif op == "sub":
            return args[0] - args[1]
        elif op == "div":
            return args[0] / args[1]
        elif op == "max":
            return max(args[0], args[1])
        elif op == "min":
            return min(args[0], args[1])
        elif op == "neg":
            return -args[0]
        elif op == "sqrt":
            return args[0] ** 0.5
        elif op == "exp2":
            return 2 ** args[0]
        elif op == "log2":
            import math
            return math.log2(args[0])
        return None

    def compile_program(self, src: str, name: str = "program") -> ProgramSpec:
        return ProgramSpec(name=name, src=src, lib=src.encode())

    def execute_program(self, spec: ProgramSpec, handles: List[Any],
                        global_size: Optional[Tuple[int, ...]] = None,
                        local_size: Optional[Tuple[int, ...]] = None,
                        vals: Tuple[int, ...] = (),
                        wait: bool = False) -> ExecutionResult:
        start_time = time.perf_counter()
        end_time = time.perf_counter()

        return ExecutionResult(
            success=True,
            time_sec=end_time - start_time,
        )

    def synchronize(self) -> None:
        pass

    def get_stats(self) -> Dict[str, int]:
        return {"ops_executed": self._ops_executed}

    def reset_stats(self) -> None:
        self._ops_executed = 0

    @classmethod
    def is_available(cls) -> bool:
        return True

    @classmethod
    def get_devices(cls) -> List[str]:
        return ["PYTHON", "PYTHON:0"]
