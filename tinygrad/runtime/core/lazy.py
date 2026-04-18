from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generic, List, Optional, Set, Tuple, TypeVar, Union
import contextlib
import threading

from tinygrad.ir.node import IRNode, IRGraph
from tinygrad.ir.ops import IROp
from tinygrad.runtime.core.context import (
    ExecutionContext, ExecutionState, ExecutionStats, BufferHandle,
    ExecutionConfig, ExecutionMode, OptimizationConfig, OptimizationLevel,
    ExecResult,
    current_context, with_context
)
from tinygrad.runtime.core.scheduler import Scheduler, Schedule, ScheduleItem
from tinygrad.runtime.core.optimizer import Optimizer, optimize_graph, OptimizationResult
from tinygrad.backend.base import Backend
from tinygrad.backend.registry import get_backend


T = TypeVar('T')


@dataclass
class DeferredOperation:
    id: int
    graph: IRGraph
    dependencies: List[int] = field(default_factory=list)
    result: Optional[ExecResult] = None
    ready: bool = False
    executed: bool = False


@dataclass
class LazyBuffer:
    node: IRNode
    handle: Optional[BufferHandle] = None
    is_realized: bool = False
    dependencies: List[IRNode] = field(default_factory=list)


class LazyGraph:
    def __init__(self, config: Optional[ExecutionConfig] = None):
        if config is None:
            config = ExecutionConfig.lazy()
        self.config = config
        self._nodes: List[IRNode] = []
        self._outputs: List[IRNode] = []
        self._inputs: List[IRNode] = []
        self._realized: Dict[IRNode, Any] = {}
        self._is_scheduled: bool = False
        self._is_executed: bool = False

    def add_node(self, node: IRNode) -> IRNode:
        if node not in self._nodes:
            self._nodes.append(node)
            self._is_scheduled = False
            self._is_executed = False
        return node

    def add_output(self, node: IRNode) -> IRNode:
        if node not in self._outputs:
            self._outputs.append(node)
            self._is_scheduled = False
            self._is_executed = False
        return self.add_node(node)

    def add_input(self, node: IRNode) -> IRNode:
        if node not in self._inputs:
            self._inputs.append(node)
        return self.add_node(node)

    def to_graph(self) -> IRGraph:
        graph = IRGraph()
        graph.inputs = list(self._inputs)
        graph.outputs = list(self._outputs)
        return graph

    def is_realized(self, node: IRNode) -> bool:
        return node in self._realized

    def get_value(self, node: IRNode) -> Any:
        return self._realized.get(node)

    def set_value(self, node: IRNode, value: Any) -> None:
        self._realized[node] = value

    @property
    def needs_execution(self) -> bool:
        return not self._is_executed and len(self._outputs) > 0

    def mark_executed(self) -> None:
        self._is_executed = True

    def mark_scheduled(self) -> None:
        self._is_scheduled = True


class LazyExecutor:
    _global_graph: Optional[LazyGraph] = None
    _lock = threading.Lock()

    def __init__(self, config: Optional[ExecutionConfig] = None,
                 backend: Optional[Union[str, Backend]] = None):
        if config is None:
            config = ExecutionConfig.lazy()
        self.config = config
        self._graph: Optional[LazyGraph] = None
        self._executor: Optional[Any] = None
        self._backend = backend
        self._scheduler = Scheduler()
        self._optimizer: Optional[Optimizer] = None
        self._is_executing: bool = False

    @property
    def _exec(self):
        if self._executor is None:
            from tinygrad.runtime.core.executor import Executor
            self._executor = Executor(self._backend)
        return self._executor

    @property
    def graph(self) -> LazyGraph:
        if self._graph is None:
            self._graph = LazyGraph(self.config)
        return self._graph

    @property
    def optimizer(self) -> Optimizer:
        if self._optimizer is None:
            self._optimizer = Optimizer(self.config.optimization)
        return self._optimizer

    def add_operation(self, node: IRNode, is_output: bool = False) -> IRNode:
        if is_output:
            return self.graph.add_output(node)
        else:
            return self.graph.add_node(node)

    def add_input(self, node: IRNode) -> IRNode:
        return self.graph.add_input(node)

    def schedule(self) -> Schedule:
        if not self.graph.needs_execution:
            return Schedule(items=[], input_nodes=[], output_nodes=[])

        ir_graph = self.graph.to_graph()

        if self.config.opt_level != OptimizationLevel.O0:
            opt_result = self.optimizer.optimize(ir_graph)
            if opt_result.success:
                ir_graph = opt_result.optimized_graph

        schedule = self._scheduler.schedule(ir_graph)
        self.graph.mark_scheduled()
        return schedule

    def execute(self, force: bool = False) -> ExecResult:
        if self._is_executing:
            return ExecResult(
                success=False,
                error=RuntimeError("Already executing"),
            )

        if not force and self.graph._is_executed:
            return ExecResult(
                success=True,
                stats=ExecutionStats(),
                buffers=self.graph._realized,
            )

        if not self.graph.needs_execution:
            return ExecResult(
                success=True,
                stats=ExecutionStats(),
            )

        schedule = self.schedule()

        self._is_executing = True
        try:
            ctx = ExecutionContext(
                device=self.config.device,
                debug=self.config.debug,
            )

            result = self._exec.execute(schedule, context=ctx)

            if result.success:
                for node, handle in ctx.buffers.items():
                    self.graph.set_value(node, handle.handle)
                self.graph.mark_executed()

            return result
        finally:
            self._is_executing = False

    def realize(self, node: IRNode) -> Any:
        if self.graph.is_realized(node):
            return self.graph.get_value(node)

        self.graph.add_output(node)
        result = self.execute()

        if not result.success:
            raise RuntimeError(f"Failed to realize node: {result.error}")

        return self.graph.get_value(node)

    def realize_all(self) -> ExecResult:
        return self.execute(force=True)

    def clear(self) -> None:
        self._graph = None
        self._is_executing = False

    @classmethod
    def get_global(cls) -> LazyExecutor:
        with cls._lock:
            if cls._global_graph is None:
                cls._global_graph = LazyExecutor()
            return cls._global_graph

    @classmethod
    def set_global(cls, executor: Optional[LazyExecutor]) -> None:
        with cls._lock:
            cls._global_graph = executor

    @contextlib.contextmanager
    def scope(self):
        old_executor = self._global_graph
        self.set_global(self)
        try:
            yield self
        finally:
            self.set_global(old_executor)


def lazy_add(node: IRNode, is_output: bool = False) -> IRNode:
    executor = LazyExecutor.get_global()
    return executor.add_operation(node, is_output)


def lazy_execute() -> ExecResult:
    executor = LazyExecutor.get_global()
    return executor.execute()


def lazy_realize(node: IRNode) -> Any:
    executor = LazyExecutor.get_global()
    return executor.realize(node)


@contextlib.contextmanager
def lazy_scope(config: Optional[ExecutionConfig] = None):
    if config is None:
        config = ExecutionConfig.lazy()
    executor = LazyExecutor(config)
    with executor.scope():
        yield executor


@contextlib.contextmanager
def eager_scope(config: Optional[ExecutionConfig] = None):
    if config is None:
        config = ExecutionConfig.eager()

    old_executor = LazyExecutor._global_graph
    LazyExecutor.set_global(None)
    try:
        yield
    finally:
        LazyExecutor.set_global(old_executor)
