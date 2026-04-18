from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generic, List, Optional, Tuple, Type, TypeVar, Union
import weakref

from tinygrad.dtype import DType, dtypes


T = TypeVar('T')


@dataclass
class Buffer:
    device: str
    size: int
    dtype: DType
    handle: Any = None
    ref_count: int = 0
    allocated: bool = False

    def ref(self, count: int = 1) -> Buffer:
        self.ref_count += count
        return self

    def unref(self, count: int = 1) -> int:
        self.ref_count -= count
        return self.ref_count

    @property
    def nbytes(self) -> int:
        return self.size * self.dtype.itemsize

    def __repr__(self) -> str:
        return f"Buffer(device={self.device}, size={self.size}, dtype={self.dtype}, allocated={self.allocated})"


class BufferHandle:
    def __init__(self, buffer: Buffer):
        self._buffer = buffer
        buffer.ref()

    def __del__(self):
        if self._buffer.unref() <= 0 and self._buffer.allocated:
            pass

    @property
    def buffer(self) -> Buffer:
        return self._buffer

    @property
    def handle(self) -> Any:
        return self._buffer.handle

    @property
    def device(self) -> str:
        return self._buffer.device

    @property
    def size(self) -> int:
        return self._buffer.size

    @property
    def dtype(self) -> DType:
        return self._buffer.dtype

    @property
    def nbytes(self) -> int:
        return self._buffer.nbytes

    def __repr__(self) -> str:
        return f"BufferHandle({self._buffer})"


@dataclass
class ProgramSpec:
    name: str
    src: str
    lib: Optional[bytes] = None
    global_size: Tuple[int, ...] = (1, 1, 1)
    local_size: Optional[Tuple[int, ...]] = None
    inputs: List[int] = field(default_factory=list)
    outputs: List[int] = field(default_factory=list)
    aux: Tuple[Any, ...] = field(default_factory=tuple)
    runtimevars: Dict[str, int] = field(default_factory=dict)


@dataclass
class ExecutionResult:
    success: bool
    error: Optional[Exception] = None
    time_sec: Optional[float] = None


class Backend(ABC):
    name: str = "base"
    supported_dtypes: List[DType] = field(default_factory=list)

    def __init__(self, device: str = "base"):
        self.device = device
        self._buffer_cache: Dict[int, Buffer] = {}
        self._program_cache: Dict[str, ProgramSpec] = {}

    @abstractmethod
    def allocate_buffer(self, size: int, dtype: DType) -> Any:
        pass

    @abstractmethod
    def deallocate_buffer(self, handle: Any) -> None:
        pass

    @abstractmethod
    def read_buffer(self, handle: Any, dtype: DType, offset: int, count: int) -> Any:
        pass

    @abstractmethod
    def write_buffer(self, handle: Any, dtype: DType, offset: int, value: Any) -> None:
        pass

    @abstractmethod
    def copy_buffer(self, dest_handle: Any, src_handle: Any, size: int) -> None:
        pass

    @abstractmethod
    def compile_program(self, src: str, name: str = "program") -> ProgramSpec:
        pass

    @abstractmethod
    def execute_program(self, spec: ProgramSpec, handles: List[Any],
                        global_size: Optional[Tuple[int, ...]] = None,
                        local_size: Optional[Tuple[int, ...]] = None,
                        vals: Tuple[int, ...] = (),
                        wait: bool = False) -> ExecutionResult:
        pass

    @abstractmethod
    def synchronize(self) -> None:
        pass

    def create_buffer(self, size: int, dtype: DType) -> Buffer:
        handle = self.allocate_buffer(size, dtype)
        buffer = Buffer(
            device=self.device,
            size=size,
            dtype=dtype,
            handle=handle,
            allocated=True,
        )
        self._buffer_cache[id(handle)] = buffer
        return buffer

    def destroy_buffer(self, buffer: Buffer) -> None:
        if buffer.handle is not None and buffer.allocated:
            self.deallocate_buffer(buffer.handle)
            buffer.allocated = False
            if id(buffer.handle) in self._buffer_cache:
                del self._buffer_cache[id(buffer.handle)]

    def get_buffer(self, handle: Any) -> Optional[Buffer]:
        return self._buffer_cache.get(id(handle))

    def supports_dtype(self, dtype: DType) -> bool:
        if not self.supported_dtypes:
            return True
        return dtype in self.supported_dtypes

    @classmethod
    def is_available(cls) -> bool:
        return True

    @classmethod
    def get_devices(cls) -> List[str]:
        return [cls.name]

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(device={self.device})"


class CompiledBackend(Backend):
    name: str = "compiled"

    def __init__(self, device: str = "compiled"):
        super().__init__(device)
        self._compiler_cache: Dict[str, ProgramSpec] = {}

    @abstractmethod
    def get_compiler(self) -> Any:
        pass

    @abstractmethod
    def get_renderer(self) -> Any:
        pass

    def compile_cached(self, src: str, name: str = "program") -> ProgramSpec:
        cache_key = f"{self.device}:{name}:{hash(src)}"
        if cache_key in self._compiler_cache:
            return self._compiler_cache[cache_key]

        spec = self.compile_program(src, name)
        self._compiler_cache[cache_key] = spec
        return spec


class InterpretedBackend(Backend):
    name: str = "interpreted"

    def __init__(self, device: str = "interpreted"):
        super().__init__(device)

    @abstractmethod
    def execute_op(self, op: str, *args: Any, **kwargs: Any) -> Any:
        pass
