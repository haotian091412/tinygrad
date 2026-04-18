# flake8: noqa: E702
# allow semicolons to put multiple ops on one line
from __future__ import annotations
from enum import auto, IntEnum, Enum
from typing import Final

class FastEnum(IntEnum):
    def __str__(self): return Enum.__str__(self)
    def __repr__(x): return str(x)
    @staticmethod
    def _generate_next_value_(_, __, ___, last_values): return 1 + max([0, *last_values, *[max(c) for c in FastEnum.__subclasses__()]])

class Ops(FastEnum):
    DEFINE_VAR = auto(); BIND = auto()
    SPECIAL = auto()
    DEFINE_LOCAL = auto(); DEFINE_REG = auto()
    NOOP = auto(); REWRITE_ERROR = auto()
    PARAM = auto(); FUNCTION = auto(); CALL = auto()
    PROGRAM = auto(); LINEAR = auto(); SOURCE = auto(); BINARY = auto()
    SINK = auto(); AFTER = auto(); GROUP = auto(); BEAM = auto()
    GEP = auto(); VECTORIZE = auto()
    TUPLE = auto(); GETTUPLE = auto()
    INDEX = auto()
    LOAD = auto(); STORE = auto()
    WMMA = auto(); SHAPED_WMMA = auto()
    CAST = auto(); BITCAST = auto(); EXP2 = auto(); LOG2 = auto(); SIN = auto()
    SQRT = auto(); RECIPROCAL = auto(); NEG = auto(); TRUNC = auto()
    ADD = auto(); MUL = auto(); SHL = auto(); SHR = auto(); IDIV = auto(); MAX = auto(); MOD = auto()
    CMPLT = auto(); CMPNE = auto(); CMPEQ = auto()
    XOR = auto(); OR = auto(); AND = auto()
    THREEFRY = auto(); SUB = auto(); FDIV = auto(); POW = auto()
    WHERE = auto(); MULACC = auto()
    BARRIER = auto(); RANGE = auto(); IF = auto(); END = auto(); ENDIF = auto()
    VCONST = auto(); CONST = auto()
    CUSTOM = auto(); CUSTOMI = auto()
    INS = auto()
    UNIQUE = auto(); DEVICE = auto()
    LUNIQUE = auto()
    CONTIGUOUS = auto(); CONTIGUOUS_BACKWARD = auto(); DETACH = auto()
    BUFFERIZE = auto(); COPY = auto(); BUFFER = auto(); BUFFER_VIEW = auto(); MSELECT = auto(); MSTACK = auto(); CUSTOM_FUNCTION = auto()
    RESHAPE = auto(); PERMUTE = auto(); EXPAND = auto(); PAD = auto(); SHRINK = auto(); FLIP = auto()
    MULTI = auto()
    REDUCE_AXIS = auto(); REDUCE = auto(); ALLREDUCE = auto()
    UNROLL = auto(); CONTRACT = auto(); VCAT = auto(); PTRCAT = auto()

class GroupOp:
    Unary: Final[set[Ops]] = {Ops.EXP2, Ops.LOG2, Ops.SIN, Ops.SQRT, Ops.RECIPROCAL, Ops.NEG, Ops.TRUNC}
    Binary: Final[set[Ops]] = {Ops.ADD, Ops.MUL, Ops.IDIV, Ops.MAX, Ops.MOD, Ops.CMPLT, Ops.CMPNE, Ops.CMPEQ,
              Ops.XOR, Ops.SHL, Ops.SHR, Ops.OR, Ops.AND, Ops.THREEFRY, Ops.SUB, Ops.FDIV, Ops.POW}
    Ternary: Final[set[Ops]] = {Ops.WHERE, Ops.MULACC}
    ALU: Final[set[Ops]] = set.union(Unary, Binary, Ternary)
    Elementwise: Final[set[Ops]] = set.union(ALU, {Ops.CAST, Ops.BITCAST})
    Defines: Final[set[Ops]] = {Ops.PARAM, Ops.DEFINE_LOCAL, Ops.DEFINE_REG}
    Irreducible: Final[set[Ops]] = {Ops.CONST, Ops.DEFINE_VAR, Ops.SPECIAL, Ops.RANGE}
    Movement: Final[set[Ops]] = {Ops.RESHAPE, Ops.EXPAND, Ops.PERMUTE, Ops.PAD, Ops.SHRINK, Ops.FLIP}
    Buffer: Final[set[Ops]] = {Ops.LOAD, Ops.STORE, Ops.CONST, Ops.DEFINE_VAR}
    Commutative: Final[set[Ops]] = {Ops.ADD, Ops.MUL, Ops.MAX, Ops.CMPNE, Ops.CMPEQ, Ops.XOR, Ops.AND, Ops.OR}
    Associative: Final[set[Ops]] = {Ops.ADD, Ops.MUL, Ops.AND, Ops.OR, Ops.MAX}
    Idempotent: Final[set[Ops]] = {Ops.OR, Ops.AND, Ops.MAX}
    Comparison: Final[set[Ops]] = {Ops.CMPLT, Ops.CMPNE, Ops.CMPEQ}
    UnsafePad: Final[set[Ops]] = {Ops.RECIPROCAL, Ops.LOG2, Ops.EXP2, Ops.IDIV, Ops.POW}
    All: Final[set[Ops]] = set(Ops)

class AxisType(Enum):
    def __repr__(self): return str(self)
    GLOBAL = auto(); WARP = auto(); LOCAL = auto(); LOOP = auto(); GROUP_REDUCE = auto(); REDUCE = auto(); UPCAST = auto(); UNROLL = auto()
    THREAD = auto(); PLACEHOLDER = auto()

axis_letters: dict[AxisType, str] = {AxisType.GLOBAL: "g", AxisType.THREAD: "t", AxisType.LOCAL: "l", AxisType.WARP: "w", AxisType.LOOP: "L", AxisType.UPCAST: "u",
                AxisType.GROUP_REDUCE: "G", AxisType.REDUCE: "R", AxisType.UNROLL: "r"}
axis_colors: dict[AxisType, str] = {AxisType.GLOBAL: "blue", AxisType.THREAD: "BLUE", AxisType.LOCAL: "cyan", AxisType.WARP: "CYAN", AxisType.LOOP: "WHITE",
               AxisType.UPCAST: "yellow", AxisType.GROUP_REDUCE: "RED", AxisType.REDUCE: "red", AxisType.UNROLL: "magenta"}
axis_to_pos: dict[AxisType, int] = {AxisType.LOOP: -1, AxisType.THREAD: 0, AxisType.GLOBAL: 0, AxisType.WARP: 1, AxisType.LOCAL: 2, AxisType.UPCAST: 3,
               AxisType.GROUP_REDUCE: 2, AxisType.REDUCE: 4, AxisType.UNROLL: 5}

range_start: dict[Ops, int] = {Ops.BUFFERIZE: 1, Ops.REDUCE: 1, Ops.STORE: 2, Ops.WMMA: 3, Ops.END: 1, Ops.CALL: 1, Ops.FUNCTION: 1,
               Ops.COPY: 2, Ops.BUFFER_VIEW: 1}

def identity_element(op: Ops, dt) -> int | float:
    return dt.const({Ops.ADD: 0, Ops.MUL: 1, Ops.MAX: dt.min}[op])
