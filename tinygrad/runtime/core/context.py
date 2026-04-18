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


class ExecutionMode(Enum):
    EAGER = "eager"
    LAZY = "lazy"


class OptimizationLevel(Enum):
    O0 = 0
    O1 = 1
    O2 = 2
    O3 = 3

    @property
    def enable_constant_folding(self) -> bool:
        return self.value >= OptimizationLevel.O0.value

    @property
    def enable_common_subexpression_elimination(self) -> bool:
        return self.value >= OptimizationLevel.O1.value

    @property
    def enable_dead_code_elimination(self) -> bool:
        return self.value >= OptimizationLevel.O1.value

    @property
    def enable_operator_fusion(self) -> bool:
        return self.value >= OptimizationLevel.O2.value

    @property
    def enable_loop_optimization(self) -> bool:
        return self.value >= OptimizationLevel.O2.value

    @property
    def enable_memopt(self) -> bool:
        return self.value >= OptimizationLevel.O3.value

    @property
    def enable_parallelization(self) -> bool:
        return self.value >= OptimizationLevel.O3.value

    @classmethod
    def from_str(cls, s: str) -> "OptimizationLevel":
        s_lower = s.lower()
        if s_lower in {"o0", "0"}:
            return cls.O0
        elif s_lower in {"o1", "1"}:
            return cls.O1
        elif s_lower in {"o2", "2"}:
            return cls.O2
        elif s_lower in {"o3", "3"}:
            return cls.O3
        else:
            return cls.O0

    @classmethod
    def from_int(cls, i: int) -> "OptimizationLevel":
        if i <= 0:
            return cls.O0
        elif i == 1:
            return cls.O1
        elif i == 2:
            return cls.O2
        else:
            return cls.O3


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


@dataclass
class OptimizationConfig:
    level: OptimizationLevel = OptimizationLevel.O2
    constant_folding: bool = True
    common_subexpression_elimination: bool = True
    dead_code_elimination: bool = True
    operator_fusion: bool = False
    loop_optimization: bool = False
    memopt: bool = False
    parallelization: bool = False
    custom_passes: List[str] = field(default_factory=list)

    @classmethod
    def from_level(cls, level: Union[OptimizationLevel, int, str]) -> "OptimizationConfig":
        if isinstance(level, str):
            level = OptimizationLevel.from_str(level)
        elif isinstance(level, int):
            level = OptimizationLevel.from_int(level)

        return cls(
            level=level,
            constant_folding=level.enable_constant_folding,
            common_subexpression_elimination=level.enable_common_subexpression_elimination,
            dead_code_elimination=level.enable_dead_code_elimination,
            operator_fusion=level.enable_operator_fusion,
            loop_optimization=level.enable_loop_optimization,
            memopt=level.enable_memopt,
            parallelization=level.enable_parallelization,
        )

    @classmethod
    def o0(cls) -> "OptimizationConfig":
        return cls.from_level(OptimizationLevel.O0)

    @classmethod
    def o1(cls) -> "OptimizationConfig":
        return cls.from_level(OptimizationLevel.O1)

    @classmethod
    def o2(cls) -> "OptimizationConfig":
        return cls.from_level(OptimizationLevel.O2)

    @classmethod
    def o3(cls) -> "OptimizationConfig":
        return cls.from_level(OptimizationLevel.O3)


@dataclass
class ExecutionConfig:
    mode: ExecutionMode = ExecutionMode.EAGER
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig.o2)
    device: str = "CPU"
    debug: bool = False
    profile: bool = False
    validate: bool = True
    max_workers: Optional[int] = None
    timeout_sec: Optional[float] = None
    extra_args: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def eager(cls, optimization: Union[OptimizationConfig, OptimizationLevel, int, str] = OptimizationLevel.O0,
              device: str = "CPU") -> "ExecutionConfig":
        if not isinstance(optimization, OptimizationConfig):
            optimization = OptimizationConfig.from_level(optimization)
        return cls(
            mode=ExecutionMode.EAGER,
            optimization=optimization,
            device=device,
        )

    @classmethod
    def lazy(cls, optimization: Union[OptimizationConfig, OptimizationLevel, int, str] = OptimizationLevel.O2,
             device: str = "CPU") -> "ExecutionConfig":
        if not isinstance(optimization, OptimizationConfig):
            optimization = OptimizationConfig.from_level(optimization)
        return cls(
            mode=ExecutionMode.LAZY,
            optimization=optimization,
            device=device,
        )

    @property
    def is_eager(self) -> bool:
        return self.mode == ExecutionMode.EAGER

    @property
    def is_lazy(self) -> bool:
        return self.mode == ExecutionMode.LAZY

    @property
    def opt_level(self) -> OptimizationLevel:
        return self.optimization.level


@dataclass
class ExecResult:
    success: bool
    error: Optional[Exception] = None
    stats: ExecutionStats = field(default_factory=ExecutionStats)
    outputs: Dict[str, Any] = field(default_factory=dict)
    buffers: Dict[Any, Any] = field(default_factory=dict)
    optimization_stats: Dict[str, int] = field(default_factory=dict)
    config_used: Optional[ExecutionConfig] = None

    def __bool__(self) -> bool:
        return self.success
