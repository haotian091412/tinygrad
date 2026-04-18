from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, TypeVar, Generic
from enum import Enum
import contextlib

from tinygrad.ir.node import IRNode, IRGraph
from tinygrad.ir.ops import IROp
from tinygrad.dtype import DType


T = TypeVar('T')


class ExecutionState(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class BufferHandle:
    device: str
    size: int
    dtype: DType
    handle: Any = None
    allocated: bool = False
    ref_count: int = 0

    def ref(self, count: int = 1) -> BufferHandle:
        self.ref_count += count
        return self

    def unref(self, count: int = 1) -> int:
        self.ref_count -= count
        return self.ref_count


@dataclass
class VariableBindings:
    bindings: Dict[str, int] = field(default_factory=dict)

    def get(self, name: str) -> int:
        return self.bindings[name]

    def set(self, name: str, value: int) -> None:
        self.bindings[name] = value

    def merge(self, other: VariableBindings) -> VariableBindings:
        merged = VariableBindings()
        merged.bindings = {**self.bindings, **other.bindings}
        return merged


@dataclass
class ExecutionStats:
    kernel_count: int = 0
    total_ops: int = 0
    total_mem_bytes: int = 0
    total_time_sec: float = 0.0

    def merge(self, other: ExecutionStats) -> ExecutionStats:
        return ExecutionStats(
            kernel_count=self.kernel_count + other.kernel_count,
            total_ops=self.total_ops + other.total_ops,
            total_mem_bytes=self.total_mem_bytes + other.total_mem_bytes,
            total_time_sec=self.total_time_sec + other.total_time_sec,
        )


@dataclass
class ExecutionContext:
    device: str = "CPU"
    variable_bindings: VariableBindings = field(default_factory=VariableBindings)
    buffers: Dict[IRNode, BufferHandle] = field(default_factory=dict)
    stats: ExecutionStats = field(default_factory=ExecutionStats)
    state: ExecutionState = ExecutionState.PENDING
    error: Optional[Exception] = None
    debug: bool = False

    def allocate_buffer(self, node: IRNode, size: int, dtype: DType,
                        handle: Any = None) -> BufferHandle:
        if node in self.buffers:
            return self.buffers[node]

        buffer = BufferHandle(
            device=self.device,
            size=size,
            dtype=dtype,
            handle=handle,
            allocated=handle is not None,
        )
        self.buffers[node] = buffer
        return buffer

    def get_buffer(self, node: IRNode) -> Optional[BufferHandle]:
        return self.buffers.get(node)

    def bind_variable(self, name: str, value: int) -> None:
        self.variable_bindings.set(name, value)

    def get_variable(self, name: str) -> int:
        return self.variable_bindings.get(name)

    def merge_stats(self, other: ExecutionStats) -> None:
        self.stats = self.stats.merge(other)

    @contextlib.contextmanager
    def track(self):
        self.state = ExecutionState.RUNNING
        try:
            yield self
            self.state = ExecutionState.COMPLETED
        except Exception as e:
            self.state = ExecutionState.FAILED
            self.error = e
            raise

    def __enter__(self) -> ExecutionContext:
        self.state = ExecutionState.RUNNING
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if exc_type is None:
            self.state = ExecutionState.COMPLETED
        else:
            self.state = ExecutionState.FAILED
            self.error = exc_val
        return False


class ContextManager:
    _current: Optional[ExecutionContext] = None
    _stack: List[ExecutionContext] = []

    @classmethod
    def current(cls) -> ExecutionContext:
        if cls._current is None:
            cls._current = ExecutionContext()
        return cls._current

    @classmethod
    def push(cls, ctx: ExecutionContext) -> None:
        if cls._current is not None:
            cls._stack.append(cls._current)
        cls._current = ctx

    @classmethod
    def pop(cls) -> Optional[ExecutionContext]:
        if cls._stack:
            prev = cls._current
            cls._current = cls._stack.pop()
            return prev
        return None


def current_context() -> ExecutionContext:
    return ContextManager.current()


@contextlib.contextmanager
def with_context(ctx: ExecutionContext):
    ContextManager.push(ctx)
    try:
        yield ctx
    finally:
        ContextManager.pop()
