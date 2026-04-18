from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generic, List, Optional, Set, Tuple, TypeVar, Union
import time

from tinygrad.ir.node import IRNode, IRGraph
from tinygrad.ir.ops import IROp, GroupOp
from tinygrad.runtime.core.context import (
    ExecutionContext, ExecutionState, ExecutionStats, BufferHandle,
    ExecutionConfig, ExecutionMode, OptimizationConfig, OptimizationLevel,
    current_context, with_context
)
from tinygrad.runtime.core.scheduler import Scheduler, Schedule, ScheduleItem
from tinygrad.runtime.core.optimizer import Optimizer, optimize_graph, OptimizationResult
from tinygrad.runtime.core.lazy import LazyExecutor, lazy_scope, eager_scope
from tinygrad.backend.base import Backend
from tinygrad.backend.registry import get_backend, BackendRegistry
from tinygrad.dtype import DType


T = TypeVar('T')


@dataclass
class ExecResult:
    success: bool
    error: Optional[Exception] = None
    stats: ExecutionStats = field(default_factory=ExecutionStats)
    outputs: Dict[str, Any] = field(default_factory=dict)
    buffers: Dict[IRNode, Any] = field(default_factory=dict)
    optimization_stats: Dict[str, int] = field(default_factory=dict)
    config_used: Optional[ExecutionConfig] = None

    def __bool__(self) -> bool:
        return self.success


class Executor:
    def __init__(self,
                 backend: Optional[Union[str, Backend]] = None,
                 config: Optional[ExecutionConfig] = None,
                 optimization: Optional[Union[OptimizationConfig, OptimizationLevel, int, str]] = None):
        if config is None:
            config = ExecutionConfig()

        if optimization is not None:
            if not isinstance(optimization, OptimizationConfig):
                optimization = OptimizationConfig.from_level(optimization)
            config.optimization = optimization

        if isinstance(backend, str):
            self.backend = get_backend(backend)
            config.device = backend
        elif backend is None:
            if config.device:
                self.backend = get_backend(config.device)
            else:
                self.backend = get_backend("CPU")
        else:
            self.backend = backend

        self.config = config
        self.scheduler = Scheduler()
        self._optimizer: Optional[Optimizer] = None

    @property
    def optimizer(self) -> Optimizer:
        if self._optimizer is None:
            self._optimizer = Optimizer(self.config.optimization)
        return self._optimizer

    @property
    def opt_level(self) -> OptimizationLevel:
        return self.config.opt_level

    @property
    def is_eager(self) -> bool:
        return self.config.is_eager

    @property
    def is_lazy(self) -> bool:
        return self.config.is_lazy

    def execute(self, graph_or_schedule: Union[IRGraph, Schedule, IRNode],
                context: Optional[ExecutionContext] = None,
                variable_bindings: Optional[Dict[str, int]] = None,
                optimize: bool = True) -> ExecResult:
        if context is None:
            context = current_context()

        if variable_bindings is not None:
            for name, value in variable_bindings.items():
                context.bind_variable(name, value)

        schedule: Schedule
        optimization_stats: Dict[str, int] = {}

        if isinstance(graph_or_schedule, IRGraph):
            graph = graph_or_schedule
            if optimize and self.config.opt_level != OptimizationLevel.O0:
                opt_result = self.optimizer.optimize(graph)
                if opt_result.success:
                    graph = opt_result.optimized_graph
                    optimization_stats = opt_result.stats
                else:
                    pass
            schedule = self.scheduler.schedule(graph)
        elif isinstance(graph_or_schedule, IRNode):
            graph = IRGraph()
            graph.add_output(graph_or_schedule)
            if optimize and self.config.opt_level != OptimizationLevel.O0:
                opt_result = self.optimizer.optimize(graph)
                if opt_result.success:
                    graph = opt_result.optimized_graph
                    optimization_stats = opt_result.stats
            schedule = self.scheduler.schedule(graph)
        else:
            schedule = graph_or_schedule

        start_time = time.perf_counter()

        try:
            with context.track():
                self._prepare_buffers(schedule, context)
                self._execute_schedule(schedule, context)
        except Exception as e:
            return ExecResult(
                success=False,
                error=e,
                stats=context.stats,
                optimization_stats=optimization_stats,
                config_used=self.config,
            )

        end_time = time.perf_counter()
        context.stats.total_time_sec += (end_time - start_time)

        return ExecResult(
            success=True,
            stats=context.stats,
            buffers={node: handle.handle for node, handle in context.buffers.items()},
            optimization_stats=optimization_stats,
            config_used=self.config,
        )

    def _prepare_buffers(self, schedule: Schedule, context: ExecutionContext) -> None:
        for item in schedule:
            node = item.node

            if node.op is IROp.BUFFER:
                size = node.arg
                dtype = node.dtype
                handle = self.backend.allocate_buffer(size, dtype)
                context.allocate_buffer(node, size, dtype, handle)

            elif node.op in {IROp.LOAD, IROp.STORE}:
                ptr_node = node.src[0]
                if ptr_node not in context.buffers:
                    if ptr_node.op is IROp.BUFFER:
                        size = ptr_node.arg
                        dtype = ptr_node.dtype
                        handle = self.backend.allocate_buffer(size, dtype)
                        context.allocate_buffer(ptr_node, size, dtype, handle)

    def _execute_schedule(self, schedule: Schedule, context: ExecutionContext) -> None:
        for item in schedule:
            self._execute_item(item, context)

    def _execute_item(self, item: ScheduleItem, context: ExecutionContext) -> None:
        node = item.node

        if node.op in GroupOp.ALU:
            self._execute_alu(item, context)
        elif node.op is IROp.LOAD:
            self._execute_load(item, context)
        elif node.op is IROp.STORE:
            self._execute_store(item, context)
        elif node.op in {IROp.CONST, IROp.VCONST}:
            self._execute_const(item, context)
        elif node.op is IROp.SINK:
            for src in node.src:
                src_item = self.scheduler.get_item(src)
                if src_item:
                    self._execute_item(src_item, context)
        elif node.op in {IROp.BUFFER, IROp.PARAM, IROp.DEFINE_VAR}:
            pass
        else:
            pass

        context.stats.kernel_count += 1

    def _execute_alu(self, item: ScheduleItem, context: ExecutionContext) -> None:
        node = item.node

        if node.op in {IROp.CMPLT, IROp.CMPNE, IROp.CMPEQ}:
            return

        src_values = []
        for src in node.src:
            src_handle = context.get_buffer(src)
            if src_handle and src_handle.handle is not None:
                value = self.backend.read_buffer(src_handle.handle, src.dtype, 0, 1)
                src_values.append(value)

        if len(src_values) == len(node.src):
            if node.op is IROp.ADD:
                result = src_values[0] + src_values[1]
            elif node.op is IROp.MUL:
                result = src_values[0] * src_values[1]
            elif node.op is IROp.SUB:
                result = src_values[0] - src_values[1]
            elif node.op is IROp.FDIV:
                result = src_values[0] / src_values[1]
            elif node.op is IROp.MAX:
                result = max(src_values[0], src_values[1])
            else:
                return

            output_handle = context.get_buffer(node)
            if output_handle is None:
                size = 1
                if hasattr(node.dtype, 'count') and node.dtype.count > 1:
                    size = node.dtype.count
                handle = self.backend.allocate_buffer(size, node.dtype)
                output_handle = context.allocate_buffer(node, size, node.dtype, handle)

            self.backend.write_buffer(output_handle.handle, node.dtype, 0, result)

    def _execute_load(self, item: ScheduleItem, context: ExecutionContext) -> None:
        node = item.node
        ptr_node = node.src[0]

        ptr_handle = context.get_buffer(ptr_node)
        if ptr_handle is None or ptr_handle.handle is None:
            return

        indices = []
        for idx_node in node.src[1:]:
            idx_handle = context.get_buffer(idx_node)
            if idx_handle and idx_handle.handle is not None:
                idx_val = self.backend.read_buffer(idx_handle.handle, idx_node.dtype, 0, 1)
                indices.append(idx_val)
            elif idx_node.op is IROp.CONST:
                indices.append(idx_node.arg)

        offset = 0
        if indices:
            offset = indices[0]

        value = self.backend.read_buffer(ptr_handle.handle, node.dtype, offset, 1)

        output_handle = context.get_buffer(node)
        if output_handle is None:
            handle = self.backend.allocate_buffer(1, node.dtype)
            output_handle = context.allocate_buffer(node, 1, node.dtype, handle)

        self.backend.write_buffer(output_handle.handle, node.dtype, 0, value)

    def _execute_store(self, item: ScheduleItem, context: ExecutionContext) -> None:
        node = item.node
        ptr_node = node.src[0]
        value_node = node.src[1]

        ptr_handle = context.get_buffer(ptr_node)
        if ptr_handle is None or ptr_handle.handle is None:
            return

        value_handle = context.get_buffer(value_node)
        if value_handle and value_handle.handle is not None:
            value = self.backend.read_buffer(value_handle.handle, value_node.dtype, 0, 1)
        elif value_node.op is IROp.CONST:
            value = value_node.arg
        else:
            return

        indices = []
        for idx_node in node.src[2:]:
            idx_handle = context.get_buffer(idx_node)
            if idx_handle and idx_handle.handle is not None:
                idx_val = self.backend.read_buffer(idx_handle.handle, idx_node.dtype, 0, 1)
                indices.append(idx_val)
            elif idx_node.op is IROp.CONST:
                indices.append(idx_node.arg)

        offset = 0
        if indices:
            offset = indices[0]

        self.backend.write_buffer(ptr_handle.handle, value_node.dtype, offset, value)

    def _execute_const(self, item: ScheduleItem, context: ExecutionContext) -> None:
        node = item.node
        value = node.arg

        output_handle = context.get_buffer(node)
        if output_handle is None:
            count = node.dtype.count if hasattr(node.dtype, 'count') else 1
            if isinstance(value, tuple):
                count = len(value)
            handle = self.backend.allocate_buffer(count, node.dtype)
            output_handle = context.allocate_buffer(node, count, node.dtype, handle)

        if isinstance(value, tuple):
            for i, v in enumerate(value):
                self.backend.write_buffer(output_handle.handle, node.dtype.base, i, v)
        else:
            self.backend.write_buffer(output_handle.handle, node.dtype, 0, value)


def execute(graph_or_node: Union[IRGraph, IRNode],
            backend: Optional[Union[str, Backend]] = None,
            mode: Optional[Union[str, ExecutionMode]] = None,
            optimization_level: Optional[Union[int, str, OptimizationLevel]] = None,
            variable_bindings: Optional[Dict[str, int]] = None,
            config: Optional[ExecutionConfig] = None,
            optimize: bool = True) -> ExecResult:
    if config is None:
        config = ExecutionConfig()

    if mode is not None:
        if isinstance(mode, str):
            if mode.lower() == "eager":
                config.mode = ExecutionMode.EAGER
            else:
                config.mode = ExecutionMode.LAZY
        else:
            config.mode = mode

    if optimization_level is not None:
        config.optimization = OptimizationConfig.from_level(optimization_level)

    if config.is_lazy:
        if isinstance(graph_or_node, IRNode):
            graph = IRGraph()
            graph.add_output(graph_or_node)
        else:
            graph = graph_or_node

        lazy_executor = LazyExecutor(config, backend)
        for output in graph.outputs:
            lazy_executor.add_operation(output, is_output=True)
        return lazy_executor.execute()

    executor = Executor(backend=backend, config=config)
    return executor.execute(graph_or_node, variable_bindings=variable_bindings, optimize=optimize)


def execute_graph(graph: IRGraph,
                  backend: Optional[Union[str, Backend]] = None,
                  context: Optional[ExecutionContext] = None,
                  mode: Optional[Union[str, ExecutionMode]] = None,
                  optimization_level: Optional[Union[int, str, OptimizationLevel]] = None,
                  optimize: bool = True) -> ExecResult:
    config = ExecutionConfig()
    if mode is not None:
        if isinstance(mode, str):
            if mode.lower() == "eager":
                config = ExecutionConfig.eager()
            else:
                config = ExecutionConfig.lazy()
        else:
            if mode == ExecutionMode.EAGER:
                config = ExecutionConfig.eager()
            else:
                config = ExecutionConfig.lazy()

    if optimization_level is not None:
        config.optimization = OptimizationConfig.from_level(optimization_level)

    executor = Executor(backend=backend, config=config)
    return executor.execute(graph, context=context, optimize=optimize)


def execute_nodes(nodes: List[IRNode],
                  backend: Optional[Union[str, Backend]] = None,
                  context: Optional[ExecutionContext] = None,
                  mode: Optional[Union[str, ExecutionMode]] = None,
                  optimization_level: Optional[Union[int, str, OptimizationLevel]] = None,
                  optimize: bool = True) -> ExecResult:
    graph = IRGraph()
    graph.outputs = list(nodes)
    return execute_graph(graph, backend=backend, context=context, mode=mode,
                         optimization_level=optimization_level, optimize=optimize)


def execute_eager(graph_or_node: Union[IRGraph, IRNode],
                  backend: Optional[Union[str, Backend]] = None,
                  optimization_level: Optional[Union[int, str, OptimizationLevel]] = OptimizationLevel.O0,
                  variable_bindings: Optional[Dict[str, int]] = None) -> ExecResult:
    config = ExecutionConfig.eager(optimization=optimization_level)
    return execute(graph_or_node, backend=backend, config=config, variable_bindings=variable_bindings)


def execute_lazy(graph_or_node: Union[IRGraph, IRNode],
                 backend: Optional[Union[str, Backend]] = None,
                 optimization_level: Optional[Union[int, str, OptimizationLevel]] = OptimizationLevel.O2,
                 variable_bindings: Optional[Dict[str, int]] = None) -> ExecResult:
    config = ExecutionConfig.lazy(optimization=optimization_level)
    return execute(graph_or_node, backend=backend, config=config, variable_bindings=variable_bindings)
