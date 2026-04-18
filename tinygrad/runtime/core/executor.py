from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generic, List, Optional, Set, Tuple, TypeVar, Union
import time
import threading

from tinygrad.ir.node import IRNode, IRGraph
from tinygrad.ir.ops import IROp, GroupOp
from tinygrad.runtime.core.context import (
    ExecutionContext, ExecutionState, ExecutionStats, BufferHandle,
    ExecutionOptions, OptimizationLevel, ExecutionMode,
    ProfilingStats, ProfilingResult,
    current_context, with_context
)
from tinygrad.runtime.core.scheduler import Scheduler, Schedule, ScheduleItem
from tinygrad.backend.base import Backend
from tinygrad.backend.registry import get_backend, BackendRegistry
from tinygrad.dtype import DType


T = TypeVar('T')


@dataclass
class LazyExecutionHandle:
    graph: IRGraph
    options: ExecutionOptions
    backend: Backend
    scheduled: bool = False
    _schedule: Optional[Schedule] = None
    executed: bool = False
    result: Optional[ExecResult] = None

    def __post_init__(self):
        self._lock = threading.Lock()

    def schedule(self) -> Schedule:
        with self._lock:
            if not self.scheduled:
                scheduler = Scheduler()
                self._schedule = scheduler.schedule(self.graph)
                self.scheduled = True
            return self._schedule

    def execute(self, context: Optional[ExecutionContext] = None) -> ExecResult:
        with self._lock:
            if self.executed and self.result is not None:
                return self.result

            if not self.scheduled:
                self.schedule()

            executor = Executor(self.backend, self.options)
            self.result = executor.execute(self._schedule, context=context)
            self.executed = True
            return self.result

    def is_ready(self) -> bool:
        return self.executed

    def get_result(self, timeout_ms: Optional[int] = None) -> ExecResult:
        if not self.executed:
            self.execute()
        return self.result

    def get_schedule(self) -> Optional[Schedule]:
        return self._schedule

    def __repr__(self) -> str:
        return f"LazyExecutionHandle(scheduled={self.scheduled}, executed={self.executed})"


@dataclass
class ExecResult:
    success: bool
    error: Optional[Exception] = None
    stats: ExecutionStats = field(default_factory=ExecutionStats)
    outputs: Dict[str, Any] = field(default_factory=dict)
    buffers: Dict[IRNode, Any] = field(default_factory=dict)
    profiling_stats: Optional[ProfilingStats] = None
    graph_dump: Optional[str] = None
    schedule_dump: Optional[str] = None

    def __bool__(self) -> bool:
        return self.success

    def __repr__(self) -> str:
        status = "SUCCESS" if self.success else "FAILED"
        return f"ExecResult({status}, kernels={self.stats.kernel_count}, time={self.stats.total_time_sec:.3f}s)"


class Executor:
    def __init__(self,
                 backend: Optional[Union[str, Backend]] = None,
                 options: Optional[ExecutionOptions] = None):
        if isinstance(backend, str):
            self.backend = get_backend(backend)
        elif backend is None:
            self.backend = get_backend("CPU")
        else:
            self.backend = backend

        self.options = options if options is not None else ExecutionOptions()
        self.scheduler = Scheduler()
        self.profiling_stats: Optional[ProfilingStats] = None

        if self.options.profile:
            self.profiling_stats = ProfilingStats()

    def execute(self, graph_or_schedule_or_node: Union[IRGraph, Schedule, IRNode],
                context: Optional[ExecutionContext] = None,
                variable_bindings: Optional[Dict[str, int]] = None,
                options: Optional[ExecutionOptions] = None) -> Union[ExecResult, LazyExecutionHandle]:
        effective_options = options if options is not None else self.options

        if effective_options.mode == ExecutionMode.LAZY:
            if isinstance(graph_or_schedule_or_node, (IRGraph, IRNode)):
                return self._execute_lazy(graph_or_schedule_or_node, effective_options, context)

        if context is None:
            context = current_context()

        if variable_bindings is not None:
            for name, value in variable_bindings.items():
                context.bind_variable(name, value)

        schedule: Schedule
        if isinstance(graph_or_schedule_or_node, IRGraph):
            schedule = self.scheduler.schedule(graph_or_schedule_or_node)
        elif isinstance(graph_or_schedule_or_node, IRNode):
            schedule = self.scheduler.schedule([graph_or_schedule_or_node])
        else:
            schedule = graph_or_schedule_or_node

        if effective_options.validate:
            self._validate_graph(schedule)

        if effective_options.dump_graph:
            if isinstance(graph_or_schedule_or_node, IRGraph):
                graph_dump = self._dump_graph(graph_or_schedule_or_node)
            else:
                graph_dump = None
        else:
            graph_dump = None

        if effective_options.dump_schedule:
            schedule_dump = self._dump_schedule(schedule)
        else:
            schedule_dump = None

        start_time = time.perf_counter()

        try:
            with context.track():
                self._prepare_buffers(schedule, context, effective_options)
                self._execute_schedule(schedule, context, effective_options)
        except Exception as e:
            if effective_options.debug:
                import traceback
                traceback.print_exc()
            return ExecResult(
                success=False,
                error=e,
                stats=context.stats,
                profiling_stats=self.profiling_stats,
            )

        end_time = time.perf_counter()
        context.stats.total_time_sec += (end_time - start_time)

        return ExecResult(
            success=True,
            stats=context.stats,
            buffers={node: handle.handle for node, handle in context.buffers.items()},
            profiling_stats=self.profiling_stats,
            graph_dump=graph_dump,
            schedule_dump=schedule_dump,
        )

    def _execute_lazy(self,
                      graph_or_schedule_or_node: Union[IRGraph, Schedule, IRNode],
                      options: ExecutionOptions,
                      context: Optional[ExecutionContext] = None) -> LazyExecutionHandle:
        if isinstance(graph_or_schedule_or_node, IRGraph):
            graph = graph_or_schedule_or_node
        elif isinstance(graph_or_schedule_or_node, IRNode):
            graph = IRGraph()
            graph.add_output(graph_or_schedule_or_node)
        else:
            graph = IRGraph()
            for item in graph_or_schedule_or_node:
                graph.add_output(item.node)

        return LazyExecutionHandle(
            graph=graph,
            options=options,
            backend=self.backend,
        )

    def _prepare_buffers(self, schedule: Schedule, context: ExecutionContext,
                         options: ExecutionOptions) -> None:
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

    def _execute_schedule(self, schedule: Schedule, context: ExecutionContext,
                          options: ExecutionOptions) -> None:
        for item in schedule:
            if options.timeout_ms is not None:
                pass

            self._execute_item(item, context, options)

    def _execute_item(self, item: ScheduleItem, context: ExecutionContext,
                      options: ExecutionOptions) -> None:
        node = item.node
        start_time = time.perf_counter()

        if node.op in GroupOp.ALU:
            self._execute_alu(item, context, options)
        elif node.op is IROp.LOAD:
            self._execute_load(item, context, options)
        elif node.op is IROp.STORE:
            self._execute_store(item, context, options)
        elif node.op in {IROp.CONST, IROp.VCONST}:
            self._execute_const(item, context, options)
        elif node.op is IROp.SINK:
            for src in node.src:
                src_item = self.scheduler.get_item(src)
                if src_item:
                    self._execute_item(src_item, context, options)
        elif node.op in {IROp.BUFFER, IROp.PARAM, IROp.DEFINE_VAR}:
            pass
        else:
            pass

        end_time = time.perf_counter()
        duration_ms = (end_time - start_time) * 1000

        context.stats.kernel_count += 1

        if self.profiling_stats is not None:
            profile = ProfilingResult(
                kernel_name=f"{node.op.name}_{node._node_id}",
                duration_ms=duration_ms,
            )
            self.profiling_stats.add_kernel(profile)

    def _execute_alu(self, item: ScheduleItem, context: ExecutionContext,
                     options: ExecutionOptions) -> None:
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

    def _execute_load(self, item: ScheduleItem, context: ExecutionContext,
                      options: ExecutionOptions) -> None:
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

    def _execute_store(self, item: ScheduleItem, context: ExecutionContext,
                       options: ExecutionOptions) -> None:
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

    def _execute_const(self, item: ScheduleItem, context: ExecutionContext,
                       options: ExecutionOptions) -> None:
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

    def _validate_graph(self, schedule: Schedule) -> None:
        for item in schedule:
            node = item.node
            if node.op is None:
                raise ValueError(f"Node has no op: {node}")
            if node.dtype is None:
                raise ValueError(f"Node has no dtype: {node}")

            for i, src in enumerate(node.src):
                if src is None:
                    raise ValueError(f"Node {node} has None at src[{i}]")

    def _dump_graph(self, graph: IRGraph) -> str:
        lines = ["Graph dump:", "=" * 60]
        lines.append(f"Inputs: {len(graph.inputs)}")
        lines.append(f"Outputs: {len(graph.outputs)}")
        lines.append(f"Total nodes: {len(graph.toposort())}")
        lines.append("")

        for i, node in enumerate(graph.toposort()):
            lines.append(f"  [{i}] {node.op}: dtype={node.dtype}, arg={node.arg}")
            if node.src:
                lines.append(f"        srcs: {[s.op if s else 'None' for s in node.src]}")

        return "\n".join(lines)

    def _dump_schedule(self, schedule: Schedule) -> str:
        lines = ["Schedule dump:", "=" * 60]
        lines.append(f"Total schedule items: {len(schedule)}")
        lines.append("")

        for item in schedule:
            lines.append(f"  [{item.index}] {item.node.op}")
            if item.dependencies:
                deps = [d.index for d in item.dependencies]
                lines.append(f"        depends on: {deps}")

        return "\n".join(lines)

    def set_options(self, options: ExecutionOptions) -> None:
        self.options = options
        if options.profile:
            if self.profiling_stats is None:
                self.profiling_stats = ProfilingStats()
        else:
            self.profiling_stats = None

    def get_profiling_stats(self) -> Optional[ProfilingStats]:
        return self.profiling_stats

    def reset_profiling(self) -> None:
        if self.profiling_stats is not None:
            self.profiling_stats = ProfilingStats()


def execute(graph_or_node: Union[IRGraph, IRNode],
            backend: Optional[Union[str, Backend]] = None,
            variable_bindings: Optional[Dict[str, int]] = None,
            opt: Union[int, str, OptimizationLevel] = OptimizationLevel.O2,
            mode: Union[str, ExecutionMode] = ExecutionMode.EAGER,
            debug: bool = False,
            verify: bool = False,
            profile: bool = False,
            **kwargs) -> Union[ExecResult, LazyExecutionHandle]:
    options = ExecutionOptions.create(
        opt=opt,
        mode=mode,
        debug=debug,
        verify=verify,
        profile=profile,
        **kwargs
    )
    executor = Executor(backend, options)
    return executor.execute(graph_or_node, variable_bindings=variable_bindings)


def execute_graph(graph: IRGraph,
                  backend: Optional[Union[str, Backend]] = None,
                  context: Optional[ExecutionContext] = None,
                  options: Optional[ExecutionOptions] = None) -> Union[ExecResult, LazyExecutionHandle]:
    executor = Executor(backend, options)
    return executor.execute(graph, context=context)


def execute_with_options(graph_or_node: Union[IRGraph, IRNode],
                         options: ExecutionOptions,
                         backend: Optional[Union[str, Backend]] = None,
                         context: Optional[ExecutionContext] = None) -> Union[ExecResult, LazyExecutionHandle]:
    executor = Executor(backend, options)
    return executor.execute(graph_or_node, context=context)


def execute_nodes(nodes: List[IRNode],
                  backend: Optional[Union[str, Backend]] = None,
                  context: Optional[ExecutionContext] = None,
                  options: Optional[ExecutionOptions] = None) -> Union[ExecResult, LazyExecutionHandle]:
    scheduler = Scheduler()
    schedule = scheduler.schedule(nodes)
    executor = Executor(backend, options)
    return executor.execute(schedule, context=context)


def execute_eager(graph_or_node: Union[IRGraph, IRNode],
                   backend: Optional[Union[str, Backend]] = None,
                   opt: Union[int, str, OptimizationLevel] = OptimizationLevel.O2,
                   **kwargs) -> ExecResult:
    result = execute(graph_or_node, backend=backend, opt=opt, mode=ExecutionMode.EAGER, **kwargs)
    assert isinstance(result, ExecResult), "Expected ExecResult in eager mode"
    return result


def execute_lazy(graph_or_node: Union[IRGraph, IRNode],
                 backend: Optional[Union[str, Backend]] = None,
                 opt: Union[int, str, OptimizationLevel] = OptimizationLevel.O2,
                 **kwargs) -> LazyExecutionHandle:
    result = execute(graph_or_node, backend=backend, opt=opt, mode=ExecutionMode.LAZY, **kwargs)
    assert isinstance(result, LazyExecutionHandle), "Expected LazyExecutionHandle in lazy mode"
    return result


def execute_with_profile(graph_or_node: Union[IRGraph, IRNode],
                         backend: Optional[Union[str, Backend]] = None,
                         opt: Union[int, str, OptimizationLevel] = OptimizationLevel.O2,
                         **kwargs) -> ExecResult:
    result = execute(graph_or_node, backend=backend, opt=opt, profile=True, **kwargs)
    assert isinstance(result, ExecResult), "Expected ExecResult"
    return result


def execute_debug(graph_or_node: Union[IRGraph, IRNode],
                   backend: Optional[Union[str, Backend]] = None,
                   **kwargs) -> ExecResult:
    options = ExecutionOptions.debug_build()
    executor = Executor(backend, options)
    result = executor.execute(graph_or_node, **kwargs)
    assert isinstance(result, ExecResult), "Expected ExecResult"
    return result


def execute_release(graph_or_node: Union[IRGraph, IRNode],
                    backend: Optional[Union[str, Backend]] = None,
                    **kwargs) -> ExecResult:
    options = ExecutionOptions.release_build()
    executor = Executor(backend, options)
    result = executor.execute(graph_or_node, **kwargs)
    assert isinstance(result, ExecResult), "Expected ExecResult"
    return result
