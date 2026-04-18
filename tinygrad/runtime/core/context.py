from __future__ import annotations
from dataclasses import dataclass, field, MISSING
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, TypeVar, Generic, Union
from enum import Enum, auto
import contextlib
import functools

from tinygrad.ir.node import IRNode, IRGraph
from tinygrad.ir.ops import IROp
from tinygrad.dtype import DType


T = TypeVar('T')


class OptimizationLevel(Enum):
    O0 = 0
    O1 = 1
    O2 = 2
    O3 = 3
    OMAX = 3

    @classmethod
    def from_string(cls, level: str) -> OptimizationLevel:
        level = level.upper()
        if level == "O0":
            return cls.O0
        elif level == "O1":
            return cls.O1
        elif level == "O2":
            return cls.O2
        elif level == "O3" or level == "OMAX":
            return cls.O3
        raise ValueError(f"Unknown optimization level: {level}")

    @classmethod
    def from_int(cls, level: int) -> OptimizationLevel:
        if level == 0:
            return cls.O0
        elif level == 1:
            return cls.O1
        elif level == 2:
            return cls.O2
        elif level >= 3:
            return cls.O3
        raise ValueError(f"Unknown optimization level: {level}")


class ExecutionMode(Enum):
    EAGER = auto()
    LAZY = auto()
    GRAPH = auto()
    TRACE = auto()

    @classmethod
    def from_string(cls, mode: str) -> ExecutionMode:
        mode = mode.upper()
        if mode == "EAGER":
            return cls.EAGER
        elif mode == "LAZY":
            return cls.LAZY
        elif mode == "GRAPH":
            return cls.GRAPH
        elif mode == "TRACE":
            return cls.TRACE
        raise ValueError(f"Unknown execution mode: {mode}")


@dataclass
class ExecutionOptions:
    optimization_level: OptimizationLevel = OptimizationLevel.O2
    mode: ExecutionMode = ExecutionMode.EAGER
    debug: bool = False
    verify: bool = False
    profile: bool = False
    trace: bool = False
    timeout_ms: Optional[int] = None
    memory_limit_bytes: Optional[int] = None
    validate: bool = False
    dump_graph: bool = False
    dump_schedule: bool = False
    dump_asm: bool = False
    enable_optimizations: Set[str] = field(default_factory=set)
    disable_optimizations: Set[str] = field(default_factory=set)
    backend_options: Dict[str, Any] = field(default_factory=dict)
    compile_options: Dict[str, Any] = field(default_factory=dict)
    runtime_options: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(cls,
               opt: Union[int, str, OptimizationLevel] = OptimizationLevel.O2,
               mode: Union[str, ExecutionMode] = ExecutionMode.EAGER,
               **kwargs) -> ExecutionOptions:
        if isinstance(opt, int):
            optimization_level = OptimizationLevel.from_int(opt)
        elif isinstance(opt, str):
            optimization_level = OptimizationLevel.from_string(opt)
        else:
            optimization_level = opt

        if isinstance(mode, str):
            exec_mode = ExecutionMode.from_string(mode)
        else:
            exec_mode = mode

        return cls(
            optimization_level=optimization_level,
            mode=exec_mode,
            **kwargs
        )

    @classmethod
    def debug_build(cls) -> ExecutionOptions:
        return cls.create(
            opt=OptimizationLevel.O0,
            mode=ExecutionMode.EAGER,
            debug=True,
            verify=True,
            validate=True,
        )

    @classmethod
    def release_build(cls) -> ExecutionOptions:
        return cls.create(
            opt=OptimizationLevel.O3,
            mode=ExecutionMode.GRAPH,
            debug=False,
            verify=False,
            profile=False,
        )

    @classmethod
    def profile_build(cls) -> ExecutionOptions:
        return cls.create(
            opt=OptimizationLevel.O2,
            mode=ExecutionMode.GRAPH,
            profile=True,
            trace=True,
        )

    @classmethod
    def lazy_build(cls) -> ExecutionOptions:
        return cls.create(
            opt=OptimizationLevel.O2,
            mode=ExecutionMode.LAZY,
        )

    @property
    def is_optimization_enabled(self, opt_name: str) -> bool:
        if opt_name in self.disable_optimizations:
            return False
        if opt_name in self.enable_optimizations:
            return True
        return self.optimization_level >= OptimizationLevel.O1

    def get_backend_option(self, key: str, default: Any = None) -> Any:
        return self.backend_options.get(key, default)

    def get_compile_option(self, key: str, default: Any = None) -> Any:
        return self.compile_options.get(key, default)

    def get_runtime_option(self, key: str, default: Any = None) -> Any:
        return self.runtime_options.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "optimization_level": self.optimization_level.name,
            "mode": self.mode.name,
            "debug": self.debug,
            "verify": self.verify,
            "profile": self.profile,
            "trace": self.trace,
            "timeout_ms": self.timeout_ms,
            "memory_limit_bytes": self.memory_limit_bytes,
            "validate": self.validate,
            "dump_graph": self.dump_graph,
            "dump_schedule": self.dump_schedule,
            "dump_asm": self.dump_asm,
            "enable_optimizations": list(self.enable_optimizations),
            "disable_optimizations": list(self.disable_optimizations),
            "backend_options": self.backend_options,
            "compile_options": self.compile_options,
            "runtime_options": self.runtime_options,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ExecutionOptions:
        opt = cls()
        opt.optimization_level = OptimizationLevel.from_string(data.get("optimization_level", "O2"))
        opt.mode = ExecutionMode.from_string(data.get("mode", "EAGER"))
        opt.debug = data.get("debug", False)
        opt.verify = data.get("verify", False)
        opt.profile = data.get("profile", False)
        opt.trace = data.get("trace", False)
        opt.timeout_ms = data.get("timeout_ms")
        opt.memory_limit_bytes = data.get("memory_limit_bytes")
        opt.validate = data.get("validate", False)
        opt.dump_graph = data.get("dump_graph", False)
        opt.dump_schedule = data.get("dump_schedule", False)
        opt.dump_asm = data.get("dump_asm", False)
        opt.enable_optimizations = set(data.get("enable_optimizations", []))
        opt.disable_optimizations = set(data.get("disable_optimizations", []))
        opt.backend_options = data.get("backend_options", {})
        opt.compile_options = data.get("compile_options", {})
        opt.runtime_options = data.get("runtime_options", {})
        return opt


@dataclass
class ProfilingResult:
    kernel_name: str
    duration_ms: float
    memory_read_bytes: int = 0
    memory_write_bytes: int = 0
    compute_ops: int = 0
    cache_misses: int = 0


@dataclass
class ProfilingStats:
    total_kernels: int = 0
    total_duration_ms: float = 0.0
    total_memory_read_bytes: int = 0
    total_memory_write_bytes: int = 0
    total_compute_ops: int = 0
    kernel_profiles: List[ProfilingResult] = field(default_factory=list)

    def add_kernel(self, profile: ProfilingResult) -> None:
        self.kernel_profiles.append(profile)
        self.total_kernels += 1
        self.total_duration_ms += profile.duration_ms
        self.total_memory_read_bytes += profile.memory_read_bytes
        self.total_memory_write_bytes += profile.memory_write_bytes
        self.total_compute_ops += profile.compute_ops

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "Profiling Summary",
            "=" * 60,
            f"Total kernels: {self.total_kernels}",
            f"Total duration: {self.total_duration_ms:.3f} ms",
            f"Total memory read: {self.total_memory_read_bytes / (1024*1024):.2f} MB",
            f"Total memory write: {self.total_memory_write_bytes / (1024*1024):.2f} MB",
            f"Total compute ops: {self.total_compute_ops}",
            "",
            "Top 5 kernels by duration:",
        ]

        sorted_kernels = sorted(self.kernel_profiles, key=lambda x: x.duration_ms, reverse=True)
        for i, p in enumerate(sorted_kernels[:5]):
            percentage = (p.duration_ms / self.total_duration_ms * 100) if self.total_duration_ms > 0 else 0
            lines.append(f"  {i+1}. {p.kernel_name}: {p.duration_ms:.3f} ms ({percentage:.1f}%)")

        return "\n".join(lines)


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
