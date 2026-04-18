from __future__ import annotations
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tinygrad.ir.ops import IROp, GroupOp
from tinygrad.ir.node import IRNode, IRGraph, create_node, toposort
from tinygrad.ir.builder import IRBuilder, build_simple_add
from tinygrad.runtime.core.context import (
    ExecutionContext, current_context, with_context,
    ExecutionOptions, OptimizationLevel, ExecutionMode,
    ProfilingStats, ProfilingResult
)
from tinygrad.runtime.core.scheduler import Scheduler, schedule_graph, Schedule
from tinygrad.runtime.core.executor import (
    Executor, execute, execute_graph, execute_with_options,
    execute_eager, execute_lazy, execute_with_profile,
    execute_debug, execute_release,
    ExecResult, LazyExecutionHandle
)
from tinygrad.backend.registry import BackendRegistry, get_backend, register_backend, list_backends, is_backend_available
from tinygrad.backend.base import Backend, Buffer
from tinygrad.backend.null import NullBackend
from tinygrad.backend.mock import MockBackend
from tinygrad.backend.cpu import CPUBackend, PythonBackend
from tinygrad.dtype import dtypes


def test_ir_ops():
    print("Testing IR Ops...")

    assert IROp.ADD in GroupOp.ALU
    assert IROp.MUL in GroupOp.ALU
    assert IROp.SUB in GroupOp.ALU
    assert IROp.FDIV in GroupOp.ALU
    assert IROp.MAX in GroupOp.ALU

    assert IROp.ADD in GroupOp.Commutative
    assert IROp.MUL in GroupOp.Commutative
    assert IROp.ADD in GroupOp.Associative
    assert IROp.MUL in GroupOp.Associative

    assert IROp.RESHAPE in GroupOp.Movement
    assert IROp.EXPAND in GroupOp.Movement
    assert IROp.PERMUTE in GroupOp.Movement

    print("  ✓ IR Ops test passed")


def test_ir_node():
    print("Testing IR Node...")

    const_a = create_node(IROp.CONST, dtypes.float32, arg=2.0)
    const_b = create_node(IROp.CONST, dtypes.float32, arg=3.0)

    add_node = create_node(IROp.ADD, dtypes.float32, src=(const_a, const_b))

    assert add_node.op == IROp.ADD
    assert add_node.dtype == dtypes.float32
    assert len(add_node.src) == 2
    assert add_node.src[0] is const_a
    assert add_node.src[1] is const_b

    nodes = toposort(add_node)
    assert const_a in nodes
    assert const_b in nodes
    assert add_node in nodes

    replaced = add_node.replace(op=IROp.MUL)
    assert replaced.op == IROp.MUL
    assert replaced.dtype == dtypes.float32
    assert replaced.src == add_node.src

    key1 = add_node.key
    key2 = create_node(IROp.ADD, dtypes.float32, src=(const_a, const_b)).key
    assert key1 == key2

    print("  ✓ IR Node test passed")


def test_ir_graph():
    print("Testing IR Graph...")

    graph = IRGraph()

    const_a = create_node(IROp.CONST, dtypes.float32, arg=2.0)
    const_b = create_node(IROp.CONST, dtypes.float32, arg=3.0)
    add_node = create_node(IROp.ADD, dtypes.float32, src=(const_a, const_b))

    graph.add_input(const_a)
    graph.add_input(const_b)
    graph.add_output(add_node)

    assert len(graph.inputs) == 2
    assert len(graph.outputs) == 1
    assert const_a in graph.inputs
    assert const_b in graph.inputs
    assert add_node in graph.outputs

    all_nodes = graph.toposort()
    assert const_a in all_nodes
    assert const_b in all_nodes
    assert add_node in all_nodes

    sink = graph.sink()
    assert sink.op == IROp.SINK
    assert sink.dtype == dtypes.void
    assert len(sink.src) == 1
    assert sink.src[0] is add_node

    print("  ✓ IR Graph test passed")


def test_ir_builder():
    print("Testing IR Builder...")

    builder = IRBuilder()

    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)
    add_node = builder.add(const_a, const_b)
    mul_node = builder.mul(add_node, const_a)

    assert add_node.op == IROp.ADD
    assert mul_node.op == IROp.MUL

    graph = build_simple_add(5, 7)
    assert isinstance(graph, IRGraph)
    assert len(graph.outputs) == 1

    builder.add_output(mul_node)
    assert len(builder.get_graph().outputs) == 1

    print("  ✓ IR Builder test passed")


def test_backend_registry():
    print("Testing Backend Registry...")

    backends = list_backends()
    assert "CPU" in backends
    assert "MOCK" in backends
    assert "NULL" in backends
    assert "PYTHON" in backends

    assert is_backend_available("CPU")
    assert is_backend_available("MOCK")
    assert is_backend_available("NULL")

    cpu_backend = get_backend("CPU")
    assert isinstance(cpu_backend, Backend)
    assert cpu_backend.device.startswith("CPU")

    mock_backend = get_backend("MOCK")
    assert isinstance(mock_backend, MockBackend)

    null_backend = get_backend("NULL")
    assert isinstance(null_backend, NullBackend)

    print("  ✓ Backend Registry test passed")


def test_backend_buffer_operations():
    print("Testing Backend Buffer Operations...")

    backend = get_backend("MOCK")

    handle = backend.allocate_buffer(10, dtypes.float32)
    assert handle is not None

    backend.write_buffer(handle, dtypes.float32, 0, 42.0)

    value = backend.read_buffer(handle, dtypes.float32, 0, 1)
    assert value == 42.0

    handle2 = backend.allocate_buffer(10, dtypes.float32)
    backend.write_buffer(handle2, dtypes.float32, 0, 100.0)
    backend.copy_buffer(handle, handle2, 4)

    value2 = backend.read_buffer(handle, dtypes.float32, 0, 1)
    assert value2 == 100.0

    backend.deallocate_buffer(handle)
    backend.deallocate_buffer(handle2)

    print("  ✓ Backend Buffer Operations test passed")


def test_execution_context():
    print("Testing Execution Context...")

    ctx = ExecutionContext(device="MOCK")

    assert ctx.device == "MOCK"
    assert ctx.state.value == "pending"

    ctx.bind_variable("x", 42)
    assert ctx.variable_bindings.get("x") == 42

    with with_context(ctx):
        current = current_context()
        assert current is ctx
        assert current.device == "MOCK"

    assert ctx.stats.kernel_count == 0
    assert ctx.stats.total_ops == 0

    print("  ✓ Execution Context test passed")


def test_scheduler():
    print("Testing Scheduler...")

    scheduler = Scheduler()

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)
    add_node = builder.add(const_a, const_b)
    mul_node = builder.mul(add_node, const_a)
    builder.add_output(mul_node)

    graph = builder.get_graph()
    schedule = scheduler.schedule(graph)

    assert isinstance(schedule, Schedule)
    assert len(schedule) > 0

    for item in schedule:
        assert item.node is not None
        assert item.index >= 0

    schedule2 = schedule_graph(graph)
    assert isinstance(schedule2, Schedule)

    print("  ✓ Scheduler test passed")


def test_executor():
    print("Testing Executor...")

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)
    add_node = builder.add(const_a, const_b)
    builder.add_output(add_node)

    graph = builder.get_graph()

    executor = Executor("MOCK")
    result = executor.execute(graph)

    assert isinstance(result, ExecResult)
    assert result.success

    result2 = execute(graph, backend="MOCK")
    assert isinstance(result2, ExecResult)
    assert result2.success

    result3 = execute_graph(graph, backend="MOCK")
    assert isinstance(result3, ExecResult)
    assert result3.success

    print("  ✓ Executor test passed")


def test_mock_backend_features():
    print("Testing Mock Backend Features...")

    backend = get_backend("MOCK")
    assert isinstance(backend, MockBackend)

    backend.reset_stats()
    backend._buffers.clear()

    stats = backend.get_stats()
    assert "interpreter" in stats
    assert "compile_time" in stats
    assert "execute_time" in stats
    assert "buffer_count" in stats
    assert stats["buffer_count"] == 0

    handle1 = backend.allocate_buffer(5, dtypes.float32)
    handle2 = backend.allocate_buffer(10, dtypes.float32)
    stats = backend.get_stats()
    assert stats["buffer_count"] == 2

    spec = backend.compile_program("test code", "test_program")
    assert spec.name == "test_program"
    assert spec.src == "test code"

    result = backend.execute_program(spec, [handle1, handle2])
    assert result.success

    backend.deallocate_buffer(handle1)
    backend.deallocate_buffer(handle2)

    backend.reset_stats()
    stats = backend.get_stats()
    assert stats["interpreter"]["ops_executed"] == 0
    assert stats["interpreter"]["memory_accessed"] == 0
    assert stats["buffer_count"] == 0

    print("  ✓ Mock Backend Features test passed")


def test_null_backend():
    print("Testing Null Backend...")

    backend = get_backend("NULL")
    assert isinstance(backend, NullBackend)

    handle = backend.allocate_buffer(100, dtypes.float32)
    assert handle is not None

    backend.write_buffer(handle, dtypes.float32, 0, 123.45)

    backend.deallocate_buffer(handle)

    spec = backend.compile_program("void test() {}", "test")
    assert spec.name == "test"

    result = backend.execute_program(spec, [])
    assert result.success

    backend.synchronize()

    print("  ✓ Null Backend test passed")


def test_python_backend():
    print("Testing Python Backend...")

    backend = PythonBackend(device="PYTHON:TEST")

    result_add = backend.execute_op("add", 2, 3)
    assert result_add == 5

    result_mul = backend.execute_op("mul", 4, 5)
    assert result_mul == 20

    result_sub = backend.execute_op("sub", 10, 3)
    assert result_sub == 7

    result_div = backend.execute_op("div", 10, 2)
    assert result_div == 5.0

    result_max = backend.execute_op("max", 5, 10)
    assert result_max == 10

    result_neg = backend.execute_op("neg", 5)
    assert result_neg == -5

    stats = backend.get_stats()
    assert stats["ops_executed"] > 0

    backend.reset_stats()
    stats = backend.get_stats()
    assert stats["ops_executed"] == 0

    print("  ✓ Python Backend test passed")


def test_full_pipeline():
    print("Testing Full Pipeline...")

    print("  Step 1: Build IR graph...")
    builder = IRBuilder()

    a_val = 2.0
    b_val = 3.0

    const_a = builder.const(a_val, dtypes.float32)
    const_b = builder.const(b_val, dtypes.float32)

    add_result = builder.add(const_a, const_b)
    mul_result = builder.mul(add_result, const_a)

    builder.add_output(mul_result)
    graph = builder.get_graph()

    print("  Step 2: Schedule the graph...")
    scheduler = Scheduler()
    schedule = scheduler.schedule(graph)

    print(f"    Scheduled {len(schedule)} items")
    for item in schedule:
        print(f"      {item.index}: {item.node.op}")

    print("  Step 3: Execute the graph...")
    executor = Executor("MOCK")
    result = executor.execute(graph)

    assert result.success, f"Execution failed: {result.error}"
    print(f"    Execution stats: {result.stats.kernel_count} kernels")

    print("  Step 4: Verify with different backends...")
    for backend_name in ["MOCK", "NULL", "PYTHON", "CPU"]:
        if is_backend_available(backend_name):
            result2 = execute(graph, backend=backend_name)
            assert result2.success, f"Backend {backend_name} failed"
            print(f"    {backend_name}: ✓")

    print("  ✓ Full Pipeline test passed")


def test_optimization_levels():
    print("Testing Optimization Levels...")

    assert OptimizationLevel.O0.value == 0
    assert OptimizationLevel.O1.value == 1
    assert OptimizationLevel.O2.value == 2
    assert OptimizationLevel.O3.value == 3
    assert OptimizationLevel.OMAX.value == 3

    assert OptimizationLevel.from_string("O0") == OptimizationLevel.O0
    assert OptimizationLevel.from_string("O1") == OptimizationLevel.O1
    assert OptimizationLevel.from_string("O2") == OptimizationLevel.O2
    assert OptimizationLevel.from_string("O3") == OptimizationLevel.O3
    assert OptimizationLevel.from_string("OMAX") == OptimizationLevel.O3

    assert OptimizationLevel.from_int(0) == OptimizationLevel.O0
    assert OptimizationLevel.from_int(1) == OptimizationLevel.O1
    assert OptimizationLevel.from_int(2) == OptimizationLevel.O2
    assert OptimizationLevel.from_int(3) == OptimizationLevel.O3
    assert OptimizationLevel.from_int(99) == OptimizationLevel.O3

    print("  ✓ Optimization Levels test passed")


def test_execution_modes():
    print("Testing Execution Modes...")

    assert ExecutionMode.EAGER is not None
    assert ExecutionMode.LAZY is not None
    assert ExecutionMode.GRAPH is not None
    assert ExecutionMode.TRACE is not None

    assert ExecutionMode.from_string("EAGER") == ExecutionMode.EAGER
    assert ExecutionMode.from_string("LAZY") == ExecutionMode.LAZY
    assert ExecutionMode.from_string("GRAPH") == ExecutionMode.GRAPH
    assert ExecutionMode.from_string("TRACE") == ExecutionMode.TRACE

    print("  ✓ Execution Modes test passed")


def test_execution_options():
    print("Testing Execution Options...")

    options = ExecutionOptions()
    assert options.optimization_level == OptimizationLevel.O2
    assert options.mode == ExecutionMode.EAGER
    assert options.debug == False
    assert options.verify == False
    assert options.profile == False

    options2 = ExecutionOptions.create(opt=0, mode="EAGER")
    assert options2.optimization_level == OptimizationLevel.O0
    assert options2.mode == ExecutionMode.EAGER

    options3 = ExecutionOptions.create(opt="O3", mode="LAZY", debug=True, verify=True)
    assert options3.optimization_level == OptimizationLevel.O3
    assert options3.mode == ExecutionMode.LAZY
    assert options3.debug == True
    assert options3.verify == True

    options4 = ExecutionOptions.debug_build()
    assert options4.optimization_level == OptimizationLevel.O0
    assert options4.mode == ExecutionMode.EAGER
    assert options4.debug == True
    assert options4.verify == True
    assert options4.validate == True

    options5 = ExecutionOptions.release_build()
    assert options5.optimization_level == OptimizationLevel.O3
    assert options5.mode == ExecutionMode.GRAPH
    assert options5.debug == False

    options6 = ExecutionOptions.profile_build()
    assert options6.profile == True
    assert options6.trace == True

    options7 = ExecutionOptions.lazy_build()
    assert options7.optimization_level == OptimizationLevel.O2
    assert options7.mode == ExecutionMode.LAZY

    options_dict = options3.to_dict()
    assert options_dict["optimization_level"] == "O3"
    assert options_dict["mode"] == "LAZY"
    assert options_dict["debug"] == True

    options8 = ExecutionOptions.from_dict(options_dict)
    assert options8.optimization_level == OptimizationLevel.O3
    assert options8.mode == ExecutionMode.LAZY
    assert options8.debug == True

    print("  ✓ Execution Options test passed")


def test_execute_with_optimization_levels():
    print("Testing Execute with Optimization Levels...")

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)
    add_result = builder.add(const_a, const_b)
    builder.add_output(add_result)
    graph = builder.get_graph()

    result0 = execute(graph, backend="MOCK", opt=0)
    assert isinstance(result0, ExecResult)
    assert result0.success

    result1 = execute(graph, backend="MOCK", opt=1)
    assert isinstance(result1, ExecResult)
    assert result1.success

    result2 = execute(graph, backend="MOCK", opt=2)
    assert isinstance(result2, ExecResult)
    assert result2.success

    result3 = execute(graph, backend="MOCK", opt=3)
    assert isinstance(result3, ExecResult)
    assert result3.success

    result_str = execute(graph, backend="MOCK", opt="O3")
    assert isinstance(result_str, ExecResult)
    assert result_str.success

    print("  ✓ Execute with Optimization Levels test passed")


def test_eager_vs_lazy_execution():
    print("Testing Eager vs Lazy Execution...")

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)
    add_result = builder.add(const_a, const_b)
    builder.add_output(add_result)
    graph = builder.get_graph()

    eager_result = execute_eager(graph, backend="MOCK")
    assert isinstance(eager_result, ExecResult)
    assert eager_result.success

    lazy_handle = execute_lazy(graph, backend="MOCK")
    assert isinstance(lazy_handle, LazyExecutionHandle)
    assert lazy_handle.scheduled == False
    assert lazy_handle.executed == False

    schedule = lazy_handle.schedule()
    assert isinstance(schedule, Schedule)
    assert lazy_handle.scheduled == True
    assert lazy_handle.executed == False

    assert lazy_handle.is_ready() == False

    result = lazy_handle.execute()
    assert isinstance(result, ExecResult)
    assert result.success
    assert lazy_handle.executed == True
    assert lazy_handle.is_ready() == True

    result2 = lazy_handle.get_result()
    assert result2 is result

    print("  ✓ Eager vs Lazy Execution test passed")


def test_profile_execution():
    print("Testing Profile Execution...")

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)
    add_result = builder.add(const_a, const_b)
    mul_result = builder.mul(add_result, const_a)
    builder.add_output(mul_result)
    graph = builder.get_graph()

    result = execute_with_profile(graph, backend="MOCK")
    assert isinstance(result, ExecResult)
    assert result.success
    assert result.profiling_stats is not None

    assert result.profiling_stats.total_kernels > 0
    assert result.profiling_stats.total_duration_ms > 0

    print(f"    Profiling stats: {result.profiling_stats.total_kernels} kernels, "
          f"{result.profiling_stats.total_duration_ms:.3f} ms")

    summary = result.profiling_stats.summary()
    assert "Profiling Summary" in summary
    assert len(summary) > 0

    print("  ✓ Profile Execution test passed")


def test_debug_and_release_modes():
    print("Testing Debug and Release Modes...")

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)
    add_result = builder.add(const_a, const_b)
    builder.add_output(add_result)
    graph = builder.get_graph()

    debug_result = execute_debug(graph, backend="MOCK")
    assert isinstance(debug_result, ExecResult)
    assert debug_result.success

    release_result = execute_release(graph, backend="MOCK")
    assert isinstance(release_result, ExecResult)
    assert release_result.success

    print("  ✓ Debug and Release Modes test passed")


def test_execute_with_options():
    print("Testing Execute with Options...")

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)
    add_result = builder.add(const_a, const_b)
    builder.add_output(add_result)
    graph = builder.get_graph()

    options = ExecutionOptions.create(
        opt="O3",
        mode="EAGER",
        debug=True,
        verify=True,
        profile=True,
        validate=True,
    )

    result = execute_with_options(graph, options, backend="MOCK")
    assert isinstance(result, ExecResult)
    assert result.success

    print("  ✓ Execute with Options test passed")


def test_dump_graph_and_schedule():
    print("Testing Dump Graph and Schedule...")

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)
    add_result = builder.add(const_a, const_b)
    builder.add_output(add_result)
    graph = builder.get_graph()

    options = ExecutionOptions.create(
        opt="O0",
        mode="EAGER",
        dump_graph=True,
        dump_schedule=True,
    )

    result = execute_with_options(graph, options, backend="MOCK")
    assert isinstance(result, ExecResult)
    assert result.success

    assert result.graph_dump is not None
    assert "Graph dump" in result.graph_dump

    assert result.schedule_dump is not None
    assert "Schedule dump" in result.schedule_dump

    print("    Graph dump preview:")
    for line in result.graph_dump.split("\n")[:5]:
        print(f"      {line}")

    print("  ✓ Dump Graph and Schedule test passed")


def run_all_tests():
    print("=" * 60)
    print("Running all tests for IR/Runtime/Backend refactoring")
    print("=" * 60)
    print()

    tests = [
        ("IR Ops", test_ir_ops),
        ("IR Node", test_ir_node),
        ("IR Graph", test_ir_graph),
        ("IR Builder", test_ir_builder),
        ("Backend Registry", test_backend_registry),
        ("Backend Buffer Operations", test_backend_buffer_operations),
        ("Execution Context", test_execution_context),
        ("Optimization Levels", test_optimization_levels),
        ("Execution Modes", test_execution_modes),
        ("Execution Options", test_execution_options),
        ("Scheduler", test_scheduler),
        ("Executor", test_executor),
        ("Execute with Optimization Levels", test_execute_with_optimization_levels),
        ("Eager vs Lazy Execution", test_eager_vs_lazy_execution),
        ("Profile Execution", test_profile_execution),
        ("Debug and Release Modes", test_debug_and_release_modes),
        ("Execute with Options", test_execute_with_options),
        ("Dump Graph and Schedule", test_dump_graph_and_schedule),
        ("Mock Backend Features", test_mock_backend_features),
        ("Null Backend", test_null_backend),
        ("Python Backend", test_python_backend),
        ("Full Pipeline", test_full_pipeline),
    ]

    failed = []
    passed = 0

    for name, test_func in tests:
        print(f"\n{'-' * 60}")
        try:
            test_func()
            passed += 1
        except Exception as e:
            print(f"  ✗ {name} test FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed.append((name, str(e)))

    print("\n" + "=" * 60)
    print(f"Test Results: {passed}/{len(tests)} passed")
    if failed:
        print(f"Failed tests: {[f[0] for f in failed]}")
    else:
        print("All tests passed!")
    print("=" * 60)

    return len(failed) == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
