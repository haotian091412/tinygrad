from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Type
import time

from tinygrad.backend.base import (
    Backend, CompiledBackend, InterpretedBackend,
    Buffer, ProgramSpec, ExecutionResult
)
from tinygrad.backend.registry import register_backend
from tinygrad.dtype import DType, dtypes


@register_backend("NULL")
class NullBackend(Backend):
    name: str = "NULL"

    def __init__(self, device: str = "NULL"):
        super().__init__(device)
        self._next_handle: int = 1
        self._mock_buffers: Dict[int, bytearray] = {}

    def allocate_buffer(self, size: int, dtype: DType) -> int:
        handle = self._next_handle
        self._next_handle += 1
        nbytes = size * dtype.itemsize
        self._mock_buffers[handle] = bytearray(nbytes)
        return handle

    def deallocate_buffer(self, handle: Any) -> None:
        if isinstance(handle, int) and handle in self._mock_buffers:
            del self._mock_buffers[handle]

    def read_buffer(self, handle: Any, dtype: DType, offset: int, count: int) -> Any:
        if isinstance(handle, int) and handle in self._mock_buffers:
            buf = self._mock_buffers[handle]
            start = offset * dtype.itemsize
            end = start + count * dtype.itemsize
            if end > len(buf):
                raise ValueError(f"Buffer read out of bounds: {end} > {len(buf)}")

            if count == 1:
                if dtype == dtypes.float32:
                    import struct
                    return struct.unpack('f', buf[start:end])[0]
                elif dtype == dtypes.int32:
                    import struct
                    return struct.unpack('i', buf[start:end])[0]
                elif dtype == dtypes.bool:
                    return buf[start] != 0
                elif dtype == dtypes.uint8:
                    return buf[start]
            else:
                result = []
                import struct
                for i in range(count):
                    s = start + i * dtype.itemsize
                    e = s + dtype.itemsize
                    if dtype == dtypes.float32:
                        result.append(struct.unpack('f', buf[s:e])[0])
                    elif dtype == dtypes.int32:
                        result.append(struct.unpack('i', buf[s:e])[0])
                    elif dtype == dtypes.bool:
                        result.append(buf[s] != 0)
                    elif dtype == dtypes.uint8:
                        result.append(buf[s])
                return result

        return 0 if count == 1 else [0] * count

    def write_buffer(self, handle: Any, dtype: DType, offset: int, value: Any) -> None:
        if isinstance(handle, int) and handle in self._mock_buffers:
            buf = self._mock_buffers[handle]
            start = offset * dtype.itemsize

            import struct

            if isinstance(value, (list, tuple)):
                for i, v in enumerate(value):
                    s = start + i * dtype.itemsize
                    e = s + dtype.itemsize
                    if e > len(buf):
                        raise ValueError(f"Buffer write out of bounds: {e} > {len(buf)}")
                    if dtype == dtypes.float32:
                        buf[s:e] = struct.pack('f', float(v))
                    elif dtype == dtypes.int32:
                        buf[s:e] = struct.pack('i', int(v))
                    elif dtype == dtypes.bool:
                        buf[s] = 1 if v else 0
                    elif dtype == dtypes.uint8:
                        buf[s] = int(v) & 0xff
            else:
                end = start + dtype.itemsize
                if end > len(buf):
                    raise ValueError(f"Buffer write out of bounds: {end} > {len(buf)}")
                if dtype == dtypes.float32:
                    buf[start:end] = struct.pack('f', float(value))
                elif dtype == dtypes.int32:
                    buf[start:end] = struct.pack('i', int(value))
                elif dtype == dtypes.bool:
                    buf[start] = 1 if value else 0
                elif dtype == dtypes.uint8:
                    buf[start] = int(value) & 0xff

    def copy_buffer(self, dest_handle: Any, src_handle: Any, size: int) -> None:
        if (isinstance(dest_handle, int) and dest_handle in self._mock_buffers and
            isinstance(src_handle, int) and src_handle in self._mock_buffers):
            src_buf = self._mock_buffers[src_handle]
            dest_buf = self._mock_buffers[dest_handle]
            dest_buf[:size] = src_buf[:size]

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

    @classmethod
    def is_available(cls) -> bool:
        return True

    @classmethod
    def get_devices(cls) -> List[str]:
        return ["NULL", "NULL:0", "NULL:1"]
