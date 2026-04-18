from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generic, List, Optional, Set, Tuple, TypeVar, Union
import copy

from tinygrad.ir.node import IRNode, IRGraph, create_node
from tinygrad.ir.ops import IROp, GroupOp
from tinygrad.runtime.core.context import OptimizationConfig, OptimizationLevel
from tinygrad.dtype import DType, dtypes


T = TypeVar('T')


@dataclass
class OptimizationResult:
    original_graph: IRGraph
    optimized_graph: IRGraph
    config: OptimizationConfig
    stats: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return len(self.errors) == 0


class OptimizationPass:
    name: str = "base"
    description: str = "Base optimization pass"

    def __init__(self, config: OptimizationConfig):
        self.config = config
        self.stats: Dict[str, int] = {}

    def run(self, graph: IRGraph) -> IRGraph:
        raise NotImplementedError("Subclasses must implement run()")

    def apply(self, graph: IRGraph) -> Tuple[IRGraph, Dict[str, int]]:
        result = self.run(graph)
        return result, self.stats


class ConstantFoldingPass(OptimizationPass):
    name: str = "constant_folding"
    description: str = "Folds constant expressions"

    def run(self, graph: IRGraph) -> IRGraph:
        nodes = graph.toposort()
        replacements: Dict[IRNode, IRNode] = {}
        self.stats["constants_folded"] = 0

        for node in nodes:
            if node.op in GroupOp.ALU:
                can_fold = True
                const_values = []

                for src in node.src:
                    if src in replacements:
                        src = replacements[src]

                    if src.op is IROp.CONST:
                        const_values.append(src.arg)
                    elif src.op is IROp.VCONST:
                        const_values.append(src.arg)
                    else:
                        can_fold = False
                        break

                if can_fold and len(const_values) == len(node.src):
                    folded_value = self._fold_constant(node.op, const_values, node.dtype)
                    if folded_value is not None:
                        new_node = create_node(IROp.CONST, node.dtype, arg=folded_value)
                        replacements[node] = new_node
                        self.stats["constants_folded"] += 1

        new_graph = IRGraph()
        new_graph.inputs = list(graph.inputs)

        for output in graph.outputs:
            if output in replacements:
                new_graph.add_output(replacements[output])
            else:
                new_graph.add_output(output)

        return new_graph

    def _fold_constant(self, op: IROp, values: List[Any], dtype: DType) -> Any:
        try:
            if op is IROp.ADD:
                return values[0] + values[1]
            elif op is IROp.SUB:
                return values[0] - values[1]
            elif op is IROp.MUL:
                return values[0] * values[1]
            elif op is IROp.FDIV:
                return values[0] / values[1]
            elif op is IROp.MAX:
                return max(values[0], values[1])
            elif op is IROp.MIN:
                return min(values[0], values[1])
            elif op is IROp.NEG:
                return -values[0]
            elif op is IROp.ABS:
                return abs(values[0])
            elif op is IROp.SQRT:
                import math
                return math.sqrt(values[0])
            elif op is IROp.EXP2:
                return 2 ** values[0]
            elif op is IROp.LOG2:
                import math
                return math.log2(values[0])
        except (ArithmeticError, ValueError):
            pass
        return None


class CommonSubexpressionEliminationPass(OptimizationPass):
    name: str = "cse"
    description: str = "Eliminates common subexpressions"

    def run(self, graph: IRGraph) -> IRGraph:
        nodes = graph.toposort()
        expression_map: Dict[Tuple, IRNode] = {}
        replacements: Dict[IRNode, IRNode] = {}
        self.stats["expressions_removed"] = 0

        for node in nodes:
            key = self._make_key(node)

            if key in expression_map:
                replacements[node] = expression_map[key]
                self.stats["expressions_removed"] += 1
            else:
                expression_map[key] = node

        new_graph = IRGraph()
        new_graph.inputs = list(graph.inputs)

        for output in graph.outputs:
            if output in replacements:
                new_graph.add_output(replacements[output])
            else:
                new_graph.add_output(output)

        return new_graph

    def _make_key(self, node: IRNode) -> Tuple:
        src_keys = tuple(id(s) for s in node.src)
        return (node.op, node.dtype, src_keys, node.arg)


class DeadCodeEliminationPass(OptimizationPass):
    name: str = "dce"
    description: str = "Eliminates dead code"

    def run(self, graph: IRGraph) -> IRGraph:
        all_nodes = set(graph.toposort())
        required_nodes: Set[IRNode] = set()

        for output in graph.outputs:
            self._collect_required(output, required_nodes)

        dead_nodes = all_nodes - required_nodes
        self.stats["dead_nodes_removed"] = len(dead_nodes)

        new_graph = IRGraph()
        new_graph.inputs = [n for n in graph.inputs if n in required_nodes]
        new_graph.outputs = list(graph.outputs)

        return new_graph

    def _collect_required(self, node: IRNode, required: Set[IRNode]) -> None:
        if node in required:
            return
        required.add(node)
        for src in node.src:
            self._collect_required(src, required)


class OperatorFusionPass(OptimizationPass):
    name: str = "fusion"
    description: str = "Fuses adjacent operators"

    def run(self, graph: IRGraph) -> IRGraph:
        nodes = graph.toposort()
        self.stats["operators_fused"] = 0
        return graph


class LoopOptimizationPass(OptimizationPass):
    name: str = "loop_opt"
    description: str = "Optimizes loops"

    def run(self, graph: IRGraph) -> IRGraph:
        self.stats["loops_optimized"] = 0
        return graph


class MemoryOptimizationPass(OptimizationPass):
    name: str = "memopt"
    description: str = "Optimizes memory operations"

    def run(self, graph: IRGraph) -> IRGraph:
        self.stats["memory_ops_optimized"] = 0
        return graph


class ParallelizationPass(OptimizationPass):
    name: str = "parallel"
    description: str = "Identifies parallelizable operations"

    def run(self, graph: IRGraph) -> IRGraph:
        self.stats["parallelizable_ops"] = 0
        return graph


class PassRegistry:
    _passes: Dict[str, Type[OptimizationPass]] = {}

    @classmethod
    def register(cls, name: str, pass_class: Type[OptimizationPass]) -> None:
        cls._passes[name] = pass_class

    @classmethod
    def get(cls, name: str) -> Optional[Type[OptimizationPass]]:
        return cls._passes.get(name)

    @classmethod
    def list(cls) -> List[str]:
        return list(cls._passes.keys())


PassRegistry.register("constant_folding", ConstantFoldingPass)
PassRegistry.register("cse", CommonSubexpressionEliminationPass)
PassRegistry.register("dce", DeadCodeEliminationPass)
PassRegistry.register("fusion", OperatorFusionPass)
PassRegistry.register("loop_opt", LoopOptimizationPass)
PassRegistry.register("memopt", MemoryOptimizationPass)
PassRegistry.register("parallel", ParallelizationPass)


class Optimizer:
    def __init__(self, config: Optional[OptimizationConfig] = None):
        if config is None:
            config = OptimizationConfig.o2()
        self.config = config
        self._passes: List[OptimizationPass] = self._build_pass_pipeline()

    def _build_pass_pipeline(self) -> List[OptimizationPass]:
        passes: List[OptimizationPass] = []

        if self.config.constant_folding:
            passes.append(ConstantFoldingPass(self.config))

        if self.config.common_subexpression_elimination:
            passes.append(CommonSubexpressionEliminationPass(self.config))

        if self.config.dead_code_elimination:
            passes.append(DeadCodeEliminationPass(self.config))

        if self.config.operator_fusion:
            passes.append(OperatorFusionPass(self.config))

        if self.config.loop_optimization:
            passes.append(LoopOptimizationPass(self.config))

        if self.config.memopt:
            passes.append(MemoryOptimizationPass(self.config))

        if self.config.parallelization:
            passes.append(ParallelizationPass(self.config))

        for pass_name in self.config.custom_passes:
            pass_class = PassRegistry.get(pass_name)
            if pass_class:
                passes.append(pass_class(self.config))

        return passes

    def optimize(self, graph: IRGraph) -> OptimizationResult:
        current_graph = graph
        total_stats: Dict[str, int] = {}
        errors: List[str] = []

        for pass_obj in self._passes:
            try:
                current_graph, stats = pass_obj.apply(current_graph)
                for key, value in stats.items():
                    total_stats[key] = total_stats.get(key, 0) + value
            except Exception as e:
                errors.append(f"Pass {pass_obj.name} failed: {e}")

        return OptimizationResult(
            original_graph=graph,
            optimized_graph=current_graph,
            config=self.config,
            stats=total_stats,
            errors=errors,
        )

    @classmethod
    def from_level(cls, level: Union[OptimizationLevel, int, str]) -> "Optimizer":
        config = OptimizationConfig.from_level(level)
        return cls(config)

    @classmethod
    def o0(cls) -> "Optimizer":
        return cls(OptimizationConfig.o0())

    @classmethod
    def o1(cls) -> "Optimizer":
        return cls(OptimizationConfig.o1())

    @classmethod
    def o2(cls) -> "Optimizer":
        return cls(OptimizationConfig.o2())

    @classmethod
    def o3(cls) -> "Optimizer":
        return cls(OptimizationConfig.o3())


def optimize_graph(graph: IRGraph, 
                    level: Union[OptimizationLevel, int, str] = OptimizationLevel.O2,
                    config: Optional[OptimizationConfig] = None) -> OptimizationResult:
    if config is None:
        config = OptimizationConfig.from_level(level)
    
    optimizer = Optimizer(config)
    return optimizer.optimize(graph)


def optimize_nodes(nodes: List[IRNode],
                   level: Union[OptimizationLevel, int, str] = OptimizationLevel.O2,
                   config: Optional[OptimizationConfig] = None) -> OptimizationResult:
    graph = IRGraph()
    graph.outputs = list(nodes)
    return optimize_graph(graph, level, config)
