from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Type
import time
import struct

from tinygrad.backend.base import (
    Backend, CompiledBackend, InterpretedBackend,
    Buffer, ProgramSpec, ExecutionResult
)
from tinygrad.backend.registry import register_backend
from tinygrad.ir.ops import IROp, GroupOp
from tinygrad.ir.node import IRNode
from tinygrad.dtype import DType, dtypes
from tinygrad.helpers import prod


@dataclass
class MockKernel:
    name: str
    ops: List[Tuple[IROp, List[int], Any]]
    input_indices: List[int]
    output_indices: List[int]


class MockInterpreter:
    def __init__(self):
        self._ops_executed: int = 0
        self._memory_accessed: int = 0

    def execute_kernel(self, kernel: MockKernel, buffers: List[memoryview],
                        global_size: Tuple[int, ...] = (1, 1, 1),
                        local_size: Optional[Tuple[int, ...]] = None,
                        vals: Tuple[int, ...] = ()) -> Dict[str, int]:
        from tinygrad.ir.ops import IROp

        stats = {"ops": 0, "mem": 0}

        for gx in range(global_size[0]):
            for gy in range(global_size[1]) if len(global_size) > 1 else [0]:
                for gz in range(global_size[2]) if len(global_size) > 2 else [0]:
                    for op, src_indices, arg in kernel.ops:
                        stats["ops"] += 1

                        if op in GroupOp.ALU:
                            self._execute_alu(op, buffers, src_indices, arg)
                        elif op is IROp.LOAD:
                            stats["mem"] += 1
                        elif op is IROp.STORE:
                            stats["mem"] += 1

        self._ops_executed += stats["ops"]
        self._memory_accessed += stats["mem"]
        return stats

    def _execute_alu(self, op: IROp, buffers: List[memoryview],
                     src_indices: List[int], arg: Any) -> None:
        pass

    def get_stats(self) -> Dict[str, int]:
        return {
            "ops_executed": self._ops_executed,
            "memory_accessed": self._memory_accessed,
        }


@register_backend("MOCK")
class MockBackend(InterpretedBackend):
    name: str = "MOCK"

    def __init__(self, device: str = "MOCK"):
        super().__init__(device)
        self._next_handle: int = 1
        self._buffers: Dict[int, memoryview] = {}
        self._interpreter = MockInterpreter()
        self._compile_time: float = 0.0
        self._execute_time: float = 0.0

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

    def compile_program(self, src: str, name: str = "program") -> ProgramSpec:
        start_time = time.perf_counter()
        end_time = time.perf_counter()
        self._compile_time += (end_time - start_time)

        return ProgramSpec(name=name, src=src, lib=src.encode())

    def execute_program(self, spec: ProgramSpec, handles: List[Any],
                        global_size: Optional[Tuple[int, ...]] = None,
                        local_size: Optional[Tuple[int, ...]] = None,
                        vals: Tuple[int, ...] = (),
                        wait: bool = False) -> ExecutionResult:
        start_time = time.perf_counter()

        if global_size is None:
            global_size = spec.global_size if spec.global_size else (1, 1, 1)

        buffers = []
        for handle in handles:
            if isinstance(handle, int) and handle in self._buffers:
                buffers.append(self._buffers[handle])
            else:
                buffers.append(memoryview(bytearray(0)))

        end_time = time.perf_counter()
        self._execute_time += (end_time - start_time)

        return ExecutionResult(
            success=True,
            time_sec=end_time - start_time,
        )

    def execute_op(self, op: str, *args: Any, **kwargs: Any) -> Any:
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
        return None

    def synchronize(self) -> None:
        pass

    def get_stats(self) -> Dict[str, Any]:
        return {
            "interpreter": self._interpreter.get_stats(),
            "compile_time": self._compile_time,
            "execute_time": self._execute_time,
            "buffer_count": len(self._buffers),
        }

    def reset_stats(self) -> None:
        self._interpreter = MockInterpreter()
        self._compile_time = 0.0
        self._execute_time = 0.0

    @classmethod
    def is_available(cls) -> bool:
        return True

    @classmethod
    def get_devices(cls) -> List[str]:
        return ["MOCK", "MOCK:0", "MOCK:1", "MOCK:2", "MOCK:3"]
