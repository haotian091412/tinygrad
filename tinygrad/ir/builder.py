from __future__ import annotations
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar, Union

from tinygrad.ir.ops import IROp, GroupOp
from tinygrad.ir.node import IRNode, IRGraph, create_node
from tinygrad.dtype import DType, dtypes


T = TypeVar('T')


class IRBuilder:
    def __init__(self):
        self.graph = IRGraph()
        self._const_cache: Dict[Tuple[DType, Any, Optional[str]], IRNode] = {}

    def _add_to_graph(self, node: IRNode) -> IRNode:
        return self.graph.add_node(node)

    def create_op(self, op: IROp, dtype: DType, src: Tuple[IRNode, ...] = tuple(),
                  arg: Any = None, tag: Any = None) -> IRNode:
        node = create_node(op, dtype, src, arg, tag)
        return self._add_to_graph(node)

    def const(self, value: Any, dtype: DType, device: Optional[str] = None) -> IRNode:
        cache_key = (dtype, value, device)
        if cache_key in self._const_cache:
            return self._const_cache[cache_key]

        if isinstance(value, tuple):
            node = self.create_op(IROp.VCONST, dtype, arg=value)
        else:
            device_src = (self.create_op(IROp.DEVICE, dtype, arg=device),) if device else ()
            node = self.create_op(IROp.CONST, dtype, src=device_src, arg=dtype.const(value))

        self._const_cache[cache_key] = node
        return node

    def buffer(self, size: int, dtype: DType, device: str, num: Optional[int] = None) -> IRNode:
        unique = self.create_op(IROp.UNIQUE, dtype, arg=num)
        device_node = self.create_op(IROp.DEVICE, dtype, arg=device)
        return self.create_op(IROp.BUFFER, dtype, src=(unique, device_node), arg=size)

    def param(self, slot: int, dtype: DType, shape: Tuple[int, ...], device: str) -> IRNode:
        return self.create_op(IROp.PARAM, dtype, arg=slot)

    def alu(self, op: IROp, *srcs: IRNode, dtype: Optional[DType] = None) -> IRNode:
        if op not in GroupOp.ALU:
            raise ValueError(f"{op} is not an ALU operation")

        if not srcs:
            raise ValueError(f"ALU operation {op} requires at least one source")

        if dtype is None:
            dtype = srcs[0].dtype

        if op in {IROp.CMPLT, IROp.CMPNE, IROp.CMPEQ}:
            out_dtype = dtypes.bool.vec(dtype.count) if dtype.count > 1 else dtypes.bool
        else:
            out_dtype = dtype

        return self.create_op(op, out_dtype, src=tuple(srcs))

    def add(self, a: IRNode, b: IRNode) -> IRNode:
        return self.alu(IROp.ADD, a, b)

    def mul(self, a: IRNode, b: IRNode) -> IRNode:
        return self.alu(IROp.MUL, a, b)

    def sub(self, a: IRNode, b: IRNode) -> IRNode:
        return self.alu(IROp.SUB, a, b)

    def div(self, a: IRNode, b: IRNode) -> IRNode:
        return self.alu(IROp.FDIV, a, b)

    def idiv(self, a: IRNode, b: IRNode) -> IRNode:
        return self.alu(IROp.IDIV, a, b)

    def mod(self, a: IRNode, b: IRNode) -> IRNode:
        return self.alu(IROp.MOD, a, b)

    def max(self, a: IRNode, b: IRNode) -> IRNode:
        return self.alu(IROp.MAX, a, b)

    def cmplt(self, a: IRNode, b: IRNode) -> IRNode:
        return self.alu(IROp.CMPLT, a, b)

    def cmpne(self, a: IRNode, b: IRNode) -> IRNode:
        return self.alu(IROp.CMPNE, a, b)

    def cmpeq(self, a: IRNode, b: IRNode) -> IRNode:
        return self.alu(IROp.CMPEQ, a, b)

    def xor(self, a: IRNode, b: IRNode) -> IRNode:
        return self.alu(IROp.XOR, a, b)

    def or_(self, a: IRNode, b: IRNode) -> IRNode:
        return self.alu(IROp.OR, a, b)

    def and_(self, a: IRNode, b: IRNode) -> IRNode:
        return self.alu(IROp.AND, a, b)

    def shl(self, a: IRNode, b: IRNode) -> IRNode:
        return self.alu(IROp.SHL, a, b)

    def shr(self, a: IRNode, b: IRNode) -> IRNode:
        return self.alu(IROp.SHR, a, b)

    def pow(self, a: IRNode, b: IRNode) -> IRNode:
        return self.alu(IROp.POW, a, b)

    def where(self, cond: IRNode, true_val: IRNode, false_val: IRNode) -> IRNode:
        return self.alu(IROp.WHERE, cond, true_val, false_val)

    def mulacc(self, a: IRNode, b: IRNode, c: IRNode) -> IRNode:
        return self.alu(IROp.MULACC, a, b, c)

    def unary_op(self, op: IROp, x: IRNode) -> IRNode:
        if op not in GroupOp.Unary:
            raise ValueError(f"{op} is not a unary operation")
        return self.create_op(op, x.dtype, src=(x,))

    def neg(self, x: IRNode) -> IRNode:
        return self.unary_op(IROp.NEG, x)

    def sqrt(self, x: IRNode) -> IRNode:
        return self.unary_op(IROp.SQRT, x)

    def exp2(self, x: IRNode) -> IRNode:
        return self.unary_op(IROp.EXP2, x)

    def log2(self, x: IRNode) -> IRNode:
        return self.unary_op(IROp.LOG2, x)

    def sin(self, x: IRNode) -> IRNode:
        return self.unary_op(IROp.SIN, x)

    def reciprocal(self, x: IRNode) -> IRNode:
        return self.unary_op(IROp.RECIPROCAL, x)

    def trunc(self, x: IRNode) -> IRNode:
        return self.unary_op(IROp.TRUNC, x)

    def cast(self, x: IRNode, dtype: DType) -> IRNode:
        return self.create_op(IROp.CAST, dtype, src=(x,))

    def bitcast(self, x: IRNode, dtype: DType) -> IRNode:
        return self.create_op(IROp.BITCAST, dtype, src=(x,))

    def reshape(self, x: IRNode, shape: Tuple[int, ...]) -> IRNode:
        shape_arg = tuple(self.const(s, dtypes.weakint) for s in shape)
        return self.create_op(IROp.RESHAPE, x.dtype, src=(x, *shape_arg))

    def expand(self, x: IRNode, shape: Tuple[int, ...]) -> IRNode:
        shape_arg = tuple(self.const(s, dtypes.weakint) for s in shape)
        return self.create_op(IROp.EXPAND, x.dtype, src=(x, *shape_arg))

    def permute(self, x: IRNode, order: Tuple[int, ...]) -> IRNode:
        return self.create_op(IROp.PERMUTE, x.dtype, src=(x,), arg=order)

    def pad(self, x: IRNode, padding: Tuple[Tuple[int, int], ...]) -> IRNode:
        return self.create_op(IROp.PAD, x.dtype, src=(x,), arg=padding)

    def shrink(self, x: IRNode, bounds: Tuple[Tuple[int, int], ...]) -> IRNode:
        return self.create_op(IROp.SHRINK, x.dtype, src=(x,), arg=bounds)

    def flip(self, x: IRNode, axes: Tuple[int, ...]) -> IRNode:
        return self.create_op(IROp.FLIP, x.dtype, src=(x,), arg=axes)

    def reduce_axis(self, x: IRNode, op: IROp, axis: Tuple[int, ...]) -> IRNode:
        return self.create_op(IROp.REDUCE_AXIS, x.dtype, src=(x,), arg=(op, axis))

    def reduce(self, op: IROp, x: IRNode, init: IRNode) -> IRNode:
        return self.create_op(IROp.REDUCE, x.dtype, src=(x, init), arg=op)

    def load(self, ptr: IRNode, *indices: IRNode, dtype: Optional[DType] = None) -> IRNode:
        if dtype is None:
            dtype = ptr.dtype.base
        srcs = (ptr,) + indices
        return self.create_op(IROp.LOAD, dtype, src=srcs)

    def store(self, ptr: IRNode, value: IRNode, *indices: IRNode) -> IRNode:
        srcs = (ptr, value) + indices
        return self.create_op(IROp.STORE, dtypes.void, src=srcs)

    def index(self, ptr: IRNode, *indices: IRNode, ptr_dtype: bool = True) -> IRNode:
        dtype = ptr.dtype if ptr_dtype else ptr.dtype.base
        srcs = (ptr,) + indices
        return self.create_op(IROp.INDEX, dtype, src=srcs)

    def sink(self, *nodes: IRNode) -> IRNode:
        return self.create_op(IROp.SINK, dtypes.void, src=tuple(nodes))

    def after(self, node: IRNode, *deps: IRNode) -> IRNode:
        srcs = (node,) + deps
        return self.create_op(IROp.AFTER, node.dtype, src=srcs)

    def call(self, func: IRNode, *args: IRNode, **kwargs) -> IRNode:
        srcs = (func,) + args
        return self.create_op(IROp.CALL, func.dtype, src=srcs, arg=kwargs)

    def function(self, body: IRNode, *params: IRNode) -> IRNode:
        srcs = (body,) + params
        return self.create_op(IROp.FUNCTION, body.dtype, src=srcs)

    def tuple(self, *nodes: IRNode) -> IRNode:
        return self.create_op(IROp.TUPLE, dtypes.void, src=tuple(nodes))

    def gettuple(self, node: IRNode, idx: int) -> IRNode:
        in_tuple = node.src[0] if node.op is IROp.FUNCTION else node
        assert in_tuple.op is IROp.TUPLE
        return self.create_op(IROp.GETTUPLE, in_tuple.src[idx].dtype, src=(node,), arg=idx)

    def vectorize(self, node: IRNode, *others: IRNode) -> IRNode:
        vec_dtype = node.dtype.vec(len(others) + 1)
        srcs = (node,) + others
        return self.create_op(IROp.VECTORIZE, vec_dtype, src=srcs)

    def range(self, end: int, axis_id: int, axis_type: str = "LOOP") -> IRNode:
        end_node = self.const(end, dtypes.weakint)
        return self.create_op(IROp.RANGE, dtypes.weakint, src=(end_node,), arg=(axis_id, axis_type))

    def define_var(self, name: str, min_val: int, max_val: int) -> IRNode:
        return self.create_op(IROp.DEFINE_VAR, dtypes.weakint, arg=(name, min_val, max_val))

    def bind(self, var: IRNode, value: Union[int, IRNode]) -> IRNode:
        if isinstance(value, int):
            value_node = self.const(value, var.dtype)
        else:
            value_node = value
        return self.create_op(IROp.BIND, var.dtype, src=(var, value_node))

    def define_local(self, size: int, dtype: DType) -> IRNode:
        return self.create_op(IROp.DEFINE_LOCAL, dtype.ptr(size), arg=size)

    def define_reg(self, size: int, dtype: DType) -> IRNode:
        return self.create_op(IROp.DEFINE_REG, dtype.ptr(size), arg=size)

    def barrier(self, *nodes: IRNode) -> IRNode:
        return self.create_op(IROp.BARRIER, dtypes.void, src=tuple(nodes))

    def linear(self, *nodes: IRNode) -> IRNode:
        return self.create_op(IROp.LINEAR, dtypes.void, src=tuple(nodes))

    def copy(self, src: IRNode, dest_device: str) -> IRNode:
        device_node = self.create_op(IROp.DEVICE, dtypes.void, arg=dest_device)
        return self.create_op(IROp.COPY, src.dtype, src=(src, device_node))

    def contiguous(self, x: IRNode) -> IRNode:
        return self.create_op(IROp.CONTIGUOUS, x.dtype, src=(x,))

    def detach(self, x: IRNode) -> IRNode:
        return self.create_op(IROp.DETACH, x.dtype, src=(x,))

    def allreduce(self, x: IRNode, op: IROp, devices: Tuple[str, ...]) -> IRNode:
        device_node = self.create_op(IROp.DEVICE, dtypes.void, arg=devices)
        return self.create_op(IROp.ALLREDUCE, x.dtype, src=(x, device_node), arg=op)

    def add_output(self, node: IRNode) -> IRNode:
        return self.graph.add_output(node)

    def add_input(self, node: IRNode) -> IRNode:
        return self.graph.add_input(node)

    def get_graph(self) -> IRGraph:
        return self.graph


def build_simple_add(a_val: int, b_val: int, dtype: DType = dtypes.float32) -> IRGraph:
    builder = IRBuilder()
    a = builder.const(a_val, dtype)
    b = builder.const(b_val, dtype)
    result = builder.add(a, b)
    builder.add_output(result)
    return builder.get_graph()


def build_matmul_like(m: int, k: int, n: int, dtype: DType = dtypes.float32) -> IRGraph:
    builder = IRBuilder()

    a = builder.buffer(m * k, dtype, "CPU")
    b = builder.buffer(k * n, dtype, "CPU")
    c = builder.buffer(m * n, dtype, "CPU")

    builder.add_input(a)
    builder.add_input(b)
    builder.add_input(c)

    k_size = builder.const(k, dtypes.weakint)
    m_size = builder.const(m, dtypes.weakint)
    n_size = builder.const(n, dtypes.weakint)

    zero = builder.const(0.0, dtype)
    k_idx = builder.range(k, 0)
    m_idx = builder.range(m, 1)
    n_idx = builder.range(n, 2)

    a_elem = builder.load(a, builder.add(builder.mul(m_idx, k_size), k_idx))
    b_elem = builder.load(b, builder.add(builder.mul(k_idx, n_size), n_idx))
    c_idx = builder.add(builder.mul(m_idx, n_size), n_idx)
    c_old = builder.load(c, c_idx)

    product = builder.mul(a_elem, b_elem)
    sum_val = builder.add(c_old, product)
    store = builder.store(c, sum_val, c_idx)

    result = builder.after(c, store)
    builder.add_output(result)

    return builder.get_graph()
