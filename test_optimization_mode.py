from __future__ import annotations
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tinygrad.ir.node import IRNode, IRGraph, create_node
from tinygrad.ir.ops import IROp, GroupOp
from tinygrad.ir.builder import IRBuilder
from tinygrad.runtime.core import (
    Executor, ExecResult,
    execute, execute_graph, execute_nodes,
    execute_eager, execute_lazy,
    Scheduler,
    ExecutionContext, ExecutionState, ExecutionStats,
    ExecutionConfig, ExecutionMode, OptimizationConfig, OptimizationLevel,
    Optimizer, OptimizationResult,
    ConstantFoldingPass, CommonSubexpressionEliminationPass, DeadCodeEliminationPass,
    optimize_graph,
    LazyExecutor, LazyGraph,
    lazy_scope, eager_scope,
)
from tinygrad.backend.registry import get_backend
from tinygrad.dtype import dtypes


def test_optimization_level_enum():
    print("Testing OptimizationLevel enum...")

    assert OptimizationLevel.O0.value == 0
    assert OptimizationLevel.O1.value == 1
    assert OptimizationLevel.O2.value == 2
    assert OptimizationLevel.O3.value == 3

    assert OptimizationLevel.O0.enable_constant_folding
    assert not OptimizationLevel.O0.enable_common_subexpression_elimination
    assert not OptimizationLevel.O0.enable_dead_code_elimination
    assert not OptimizationLevel.O0.enable_operator_fusion
    assert not OptimizationLevel.O0.enable_loop_optimization
    assert not OptimizationLevel.O0.enable_memopt
    assert not OptimizationLevel.O0.enable_parallelization

    assert OptimizationLevel.O1.enable_constant_folding
    assert OptimizationLevel.O1.enable_common_subexpression_elimination
    assert OptimizationLevel.O1.enable_dead_code_elimination
    assert not OptimizationLevel.O1.enable_operator_fusion

    assert OptimizationLevel.O2.enable_operator_fusion
    assert OptimizationLevel.O2.enable_loop_optimization
    assert not OptimizationLevel.O2.enable_memopt

    assert OptimizationLevel.O3.enable_memopt
    assert OptimizationLevel.O3.enable_parallelization

    assert OptimizationLevel.from_str("O0") == OptimizationLevel.O0
    assert OptimizationLevel.from_str("o1") == OptimizationLevel.O1
    assert OptimizationLevel.from_str("2") == OptimizationLevel.O2
    assert OptimizationLevel.from_str("3") == OptimizationLevel.O3

    assert OptimizationLevel.from_int(0) == OptimizationLevel.O0
    assert OptimizationLevel.from_int(1) == OptimizationLevel.O1
    assert OptimizationLevel.from_int(2) == OptimizationLevel.O2
    assert OptimizationLevel.from_int(3) == OptimizationLevel.O3
    assert OptimizationLevel.from_int(-1) == OptimizationLevel.O0
    assert OptimizationLevel.from_int(100) == OptimizationLevel.O3

    print("  ✓ OptimizationLevel enum test passed")


def test_execution_mode_enum():
    print("Testing ExecutionMode enum...")

    assert ExecutionMode.EAGER.value == "eager"
    assert ExecutionMode.LAZY.value == "lazy"

    print("  ✓ ExecutionMode enum test passed")


def test_optimization_config():
    print("Testing OptimizationConfig...")

    config_o0 = OptimizationConfig.o0()
    assert config_o0.level == OptimizationLevel.O0
    assert config_o0.constant_folding
    assert not config_o0.common_subexpression_elimination

    config_o1 = OptimizationConfig.o1()
    assert config_o1.level == OptimizationLevel.O1
    assert config_o1.common_subexpression_elimination
    assert config_o1.dead_code_elimination
    assert not config_o1.operator_fusion

    config_o2 = OptimizationConfig.o2()
    assert config_o2.level == OptimizationLevel.O2
    assert config_o2.operator_fusion
    assert config_o2.loop_optimization
    assert not config_o2.memopt

    config_o3 = OptimizationConfig.o3()
    assert config_o3.level == OptimizationLevel.O3
    assert config_o3.memopt
    assert config_o3.parallelization

    config_from_int = OptimizationConfig.from_level(2)
    assert config_from_int.level == OptimizationLevel.O2

    config_from_str = OptimizationConfig.from_level("O3")
    assert config_from_str.level == OptimizationLevel.O3

    config_from_enum = OptimizationConfig.from_level(OptimizationLevel.O1)
    assert config_from_enum.level == OptimizationLevel.O1

    print("  ✓ OptimizationConfig test passed")


def test_execution_config():
    print("Testing ExecutionConfig...")

    config_default = ExecutionConfig()
    assert config_default.mode == ExecutionMode.EAGER
    assert config_default.optimization.level == OptimizationLevel.O2
    assert config_default.device == "CPU"
    assert not config_default.debug
    assert not config_default.profile
    assert config_default.validate
    assert config_default.is_eager
    assert not config_default.is_lazy

    config_eager = ExecutionConfig.eager()
    assert config_eager.mode == ExecutionMode.EAGER
    assert config_eager.optimization.level == OptimizationLevel.O0
    assert config_eager.is_eager
    assert not config_eager.is_lazy

    config_lazy = ExecutionConfig.lazy()
    assert config_lazy.mode == ExecutionMode.LAZY
    assert config_lazy.optimization.level == OptimizationLevel.O2
    assert not config_lazy.is_eager
    assert config_lazy.is_lazy

    config_eager_o2 = ExecutionConfig.eager(optimization=OptimizationLevel.O2, device="GPU")
    assert config_eager_o2.mode == ExecutionMode.EAGER
    assert config_eager_o2.optimization.level == OptimizationLevel.O2
    assert config_eager_o2.device == "GPU"

    config_custom = ExecutionConfig(
        mode=ExecutionMode.LAZY,
        optimization=OptimizationConfig.o1(),
        device="MOCK",
        debug=True,
        profile=True,
    )
    assert config_custom.mode == ExecutionMode.LAZY
    assert config_custom.optimization.level == OptimizationLevel.O1
    assert config_custom.device == "MOCK"
    assert config_custom.debug
    assert config_custom.profile
    assert config_custom.opt_level == OptimizationLevel.O1

    print("  ✓ ExecutionConfig test passed")


def test_optimizer_basic():
    print("Testing Optimizer basic...")

    optimizer_o0 = Optimizer.from_level(0)
    assert optimizer_o0.config.level == OptimizationLevel.O0

    optimizer_o1 = Optimizer.from_level(1)
    assert optimizer_o1.config.level == OptimizationLevel.O1

    optimizer_o2 = Optimizer.from_level("O2")
    assert optimizer_o2.config.level == OptimizationLevel.O2

    optimizer_o3 = Optimizer.o3()
    assert optimizer_o3.config.level == OptimizationLevel.O3

    optimizer = Optimizer(OptimizationConfig.o1())
    assert optimizer.config.level == OptimizationLevel.O1

    print("  ✓ Optimizer basic test passed")


def test_constant_folding_pass():
    print("Testing ConstantFoldingPass...")

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)
    add_node = builder.add(const_a, const_b)
    builder.add_output(add_node)
    graph = builder.get_graph()

    original_nodes = graph.toposort()
    assert len(original_nodes) >= 3

    config = OptimizationConfig(
        level=OptimizationLevel.O1,
        constant_folding=True,
        common_subexpression_elimination=False,
        dead_code_elimination=False,
    )
    optimizer = Optimizer(config)
    result = optimizer.optimize(graph)

    assert result.success
    assert "constants_folded" in result.stats
    assert result.stats["constants_folded"] > 0

    print("  ✓ ConstantFoldingPass test passed")


def test_cse_pass():
    print("Testing CommonSubexpressionEliminationPass...")

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)

    add_1 = builder.add(const_a, const_b)
    add_2 = builder.add(const_a, const_b)

    result = builder.mul(add_1, add_2)
    builder.add_output(result)
    graph = builder.get_graph()

    original_nodes = graph.toposort()

    config = OptimizationConfig(
        level=OptimizationLevel.O1,
        constant_folding=False,
        common_subexpression_elimination=True,
        dead_code_elimination=False,
    )
    optimizer = Optimizer(config)
    result = optimizer.optimize(graph)

    assert result.success
    assert "expressions_removed" in result.stats

    print("  ✓ CommonSubexpressionEliminationPass test passed")


def test_dce_pass():
    print("Testing DeadCodeEliminationPass...")

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)

    unused_add = builder.add(const_a, const_b)
    result = builder.mul(const_a, const_b)

    builder.add_output(result)
    graph = builder.get_graph()

    config = OptimizationConfig(
        level=OptimizationLevel.O1,
        constant_folding=False,
        common_subexpression_elimination=False,
        dead_code_elimination=True,
    )
    optimizer = Optimizer(config)
    result = optimizer.optimize(graph)

    assert result.success
    assert "dead_nodes_removed" in result.stats

    print("  ✓ DeadCodeEliminationPass test passed")


def test_optimize_graph_function():
    print("Testing optimize_graph() function...")

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)
    add_node = builder.add(const_a, const_b)
    builder.add_output(add_node)
    graph = builder.get_graph()

    result = optimize_graph(graph, level=OptimizationLevel.O1)

    assert isinstance(result, OptimizationResult)
    assert result.success

    result_o0 = optimize_graph(graph, level=0)
    assert result_o0.config.level == OptimizationLevel.O0

    result_o2 = optimize_graph(graph, level="O2")
    assert result_o2.config.level == OptimizationLevel.O2

    print("  ✓ optimize_graph() function test passed")


def test_executor_with_config():
    print("Testing Executor with config...")

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)
    add_node = builder.add(const_a, const_b)
    builder.add_output(add_node)
    graph = builder.get_graph()

    config = ExecutionConfig.lazy(optimization=OptimizationLevel.O1, device="MOCK")
    executor = Executor(config=config)

    assert executor.is_lazy
    assert not executor.is_eager
    assert executor.opt_level == OptimizationLevel.O1
    assert executor.backend is not None

    result = executor.execute(graph)
    assert isinstance(result, ExecResult)
    assert result.success

    print("  ✓ Executor with config test passed")


def test_execute_with_optimization_level():
    print("Testing execute() with optimization_level...")

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)
    add_node = builder.add(const_a, const_b)
    builder.add_output(add_node)
    graph = builder.get_graph()

    result_o0 = execute(graph, backend="MOCK", optimization_level=0)
    assert result_o0.success
    assert result_o0.config_used is not None
    assert result_o0.config_used.opt_level == OptimizationLevel.O0

    result_o1 = execute(graph, backend="MOCK", optimization_level=1)
    assert result_o1.success
    assert result_o1.config_used.opt_level == OptimizationLevel.O1

    result_o2 = execute(graph, backend="MOCK", optimization_level="O2")
    assert result_o2.success
    assert result_o2.config_used.opt_level == OptimizationLevel.O2

    result_o3 = execute(graph, backend="MOCK", optimization_level=OptimizationLevel.O3)
    assert result_o3.success
    assert result_o3.config_used.opt_level == OptimizationLevel.O3

    print("  ✓ execute() with optimization_level test passed")


def test_execute_with_mode():
    print("Testing execute() with mode...")

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)
    add_node = builder.add(const_a, const_b)
    builder.add_output(add_node)
    graph = builder.get_graph()

    result_eager = execute(graph, backend="MOCK", mode="eager")
    assert result_eager.success

    result_lazy = execute(graph, backend="MOCK", mode="lazy")
    assert result_lazy.success

    result_eager_enum = execute(graph, backend="MOCK", mode=ExecutionMode.EAGER)
    assert result_eager_enum.success

    result_lazy_enum = execute(graph, backend="MOCK", mode=ExecutionMode.LAZY)
    assert result_lazy_enum.success

    print("  ✓ execute() with mode test passed")


def test_execute_eager_lazy_functions():
    print("Testing execute_eager() and execute_lazy()...")

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)
    add_node = builder.add(const_a, const_b)
    builder.add_output(add_node)
    graph = builder.get_graph()

    result_eager = execute_eager(graph, backend="MOCK")
    assert result_eager.success

    result_lazy = execute_lazy(graph, backend="MOCK")
    assert result_lazy.success

    result_eager_o2 = execute_eager(graph, backend="MOCK", optimization_level=2)
    assert result_eager_o2.success

    result_lazy_o0 = execute_lazy(graph, backend="MOCK", optimization_level=0)
    assert result_lazy_o0.success

    print("  ✓ execute_eager() and execute_lazy() test passed")


def test_executor_properties():
    print("Testing Executor properties...")

    config_eager = ExecutionConfig.eager(optimization=OptimizationLevel.O2, device="MOCK")
    executor = Executor(config=config_eager)

    assert executor.is_eager
    assert not executor.is_lazy
    assert executor.opt_level == OptimizationLevel.O2
    assert isinstance(executor.optimizer, Optimizer)

    config_lazy = ExecutionConfig.lazy(optimization=OptimizationLevel.O0, device="NULL")
    executor2 = Executor(config=config_lazy)

    assert executor2.is_lazy
    assert not executor2.is_eager
    assert executor2.opt_level == OptimizationLevel.O0

    print("  ✓ Executor properties test passed")


def test_execresult_fields():
    print("Testing ExecResult fields...")

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)
    add_node = builder.add(const_a, const_b)
    builder.add_output(add_node)
    graph = builder.get_graph()

    result = execute(graph, backend="MOCK", optimization_level=1)

    assert result.success
    assert result.error is None
    assert isinstance(result.stats, ExecutionStats)
    assert isinstance(result.optimization_stats, dict)
    assert result.config_used is not None
    assert isinstance(result.buffers, dict)

    assert bool(result) == True

    print("  ✓ ExecResult fields test passed")


def test_lazy_executor_basic():
    print("Testing LazyExecutor basic...")

    config = ExecutionConfig.lazy(optimization=OptimizationLevel.O1, device="MOCK")
    lazy_executor = LazyExecutor(config)

    assert lazy_executor.config is config
    assert isinstance(lazy_executor.graph, LazyGraph)
    assert isinstance(lazy_executor.optimizer, Optimizer)

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)
    add_node = builder.add(const_a, const_b)

    lazy_executor.add_operation(add_node, is_output=True)

    assert lazy_executor.graph.needs_execution

    result = lazy_executor.execute()
    assert result.success

    assert not lazy_executor.graph.needs_execution

    print("  ✓ LazyExecutor basic test passed")


def test_lazy_scope():
    print("Testing lazy_scope...")

    builder = IRBuilder()
    const_a = builder.const(2.0, dtypes.float32)
    const_b = builder.const(3.0, dtypes.float32)
    add_node = builder.add(const_a, const_b)

    with lazy_scope() as executor:
        executor.add_operation(add_node, is_output=True)
        assert isinstance(executor, LazyExecutor)
        assert executor.graph.needs_execution

        result = executor.execute()
        assert result.success

    print("  ✓ lazy_scope test passed")


def test_eager_scope():
    print("Testing eager_scope...")

    with eager_scope():
        pass

    print("  ✓ eager_scope test passed")


def run_all_tests():
    print("=" * 60)
    print("Running tests for optimization_level and eager/lazy mode")
    print("=" * 60)
    print()

    tests = [
        ("OptimizationLevel enum", test_optimization_level_enum),
        ("ExecutionMode enum", test_execution_mode_enum),
        ("OptimizationConfig", test_optimization_config),
        ("ExecutionConfig", test_execution_config),
        ("Optimizer basic", test_optimizer_basic),
        ("ConstantFoldingPass", test_constant_folding_pass),
        ("CommonSubexpressionEliminationPass", test_cse_pass),
        ("DeadCodeEliminationPass", test_dce_pass),
        ("optimize_graph() function", test_optimize_graph_function),
        ("Executor with config", test_executor_with_config),
        ("execute() with optimization_level", test_execute_with_optimization_level),
        ("execute() with mode", test_execute_with_mode),
        ("execute_eager() and execute_lazy()", test_execute_eager_lazy_functions),
        ("Executor properties", test_executor_properties),
        ("ExecResult fields", test_execresult_fields),
        ("LazyExecutor basic", test_lazy_executor_basic),
        ("lazy_scope", test_lazy_scope),
        ("eager_scope", test_eager_scope),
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
