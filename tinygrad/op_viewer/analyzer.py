import re
from typing import Optional
from tinygrad.uop import Ops, GroupOp
from tinygrad.gradient import pm_gradient
from tinygrad.op_viewer import OpType, OperatorInfo, OperatorDetail


OP_DESCRIPTIONS = {
    Ops.EXP2: "Computes 2 raised to the power of each element: y = 2^x",
    Ops.LOG2: "Computes the base-2 logarithm of each element: y = log2(x)",
    Ops.SIN: "Computes the sine of each element: y = sin(x)",
    Ops.SQRT: "Computes the square root of each element: y = sqrt(x)",
    Ops.RECIPROCAL: "Computes the reciprocal of each element: y = 1/x",
    Ops.NEG: "Negates each element: y = -x",
    Ops.TRUNC: "Truncates each element to the nearest integer towards zero",
    Ops.ADD: "Adds two tensors element-wise: y = x1 + x2",
    Ops.MUL: "Multiplies two tensors element-wise: y = x1 * x2",
    Ops.SHL: "Left arithmetic shift: y = x1 << x2",
    Ops.SHR: "Right arithmetic shift: y = x1 >> x2",
    Ops.IDIV: "Integer division (truncate towards zero): y = x1 // x2",
    Ops.MAX: "Computes the maximum of two tensors element-wise: y = max(x1, x2)",
    Ops.MOD: "Computes the modulus: y = x1 % x2",
    Ops.CMPLT: "Less than comparison: y = x1 < x2",
    Ops.CMPNE: "Not equal comparison: y = x1 != x2",
    Ops.CMPEQ: "Equal comparison: y = x1 == x2",
    Ops.XOR: "Bitwise XOR: y = x1 ^ x2",
    Ops.OR: "Bitwise OR: y = x1 | x2",
    Ops.AND: "Bitwise AND: y = x1 & x2",
    Ops.THREEFRY: "Threefry random number generator",
    Ops.SUB: "Subtracts two tensors element-wise: y = x1 - x2",
    Ops.FDIV: "Floating-point division: y = x1 / x2",
    Ops.POW: "Computes power: y = x1^x2",
    Ops.WHERE: "Ternary selection: y = condition ? x1 : x2",
    Ops.MULACC: "Multiply-accumulate: y = x1 * x2 + x3",
    Ops.RESHAPE: "Changes the shape of a tensor without changing its data",
    Ops.PERMUTE: "Permutes the dimensions of a tensor",
    Ops.EXPAND: "Expands the dimensions of a tensor by broadcasting",
    Ops.PAD: "Pads a tensor with constant values",
    Ops.SHRINK: "Shrinks (slices) a tensor",
    Ops.FLIP: "Flips the elements of a tensor along given dimensions",
    Ops.REDUCE_AXIS: "Reduces along specified axes (sum, max, mul, etc.)",
    Ops.REDUCE: "Generic reduction operation",
    Ops.ALLREDUCE: "All-reduce operation for distributed computing",
    Ops.CAST: "Casts the dtype of a tensor",
    Ops.BITCAST: "Bitwise cast between dtypes",
    Ops.CONTIGUOUS: "Makes a tensor contiguous in memory",
    Ops.CONTIGUOUS_BACKWARD: "Backward pass for contiguous",
    Ops.DETACH: "Detaches a tensor from the computation graph",
    Ops.LOAD: "Loads from memory",
    Ops.STORE: "Stores to memory",
    Ops.BUFFER: "Buffer operation",
    Ops.BUFFER_VIEW: "Buffer view operation",
    Ops.COPY: "Copies data between devices",
    Ops.MULTI: "Multi-device operation",
    Ops.PARAM: "Parameter operation for functions",
    Ops.FUNCTION: "Function call with gradient support",
    Ops.CALL: "Opaque kernel invocation",
    Ops.BARRIER: "Memory barrier",
    Ops.RANGE: "Range operation for GPU dimensions",
    Ops.IF: "Conditional operation",
    Ops.END: "End marker",
    Ops.ENDIF: "End if marker",
    Ops.CONST: "Constant value",
    Ops.VCONST: "Vectorized constant",
    Ops.UNIQUE: "Unique identifier",
    Ops.LUNIQUE: "Local unique identifier",
    Ops.DEVICE: "Device marker",
    Ops.DEFINE_VAR: "Define variable",
    Ops.BIND: "Bind variable to value",
    Ops.SPECIAL: "Special range operation",
    Ops.DEFINE_LOCAL: "Define local memory",
    Ops.DEFINE_REG: "Define register",
    Ops.INDEX: "Index operation",
    Ops.WMMA: "Tensor core math operation",
    Ops.SHAPED_WMMA: "Shaped tensor core operation",
    Ops.BUFFERIZE: "Bufferize operation",
    Ops.MSELECT: "Multi select",
    Ops.MSTACK: "Multi stack",
    Ops.CUSTOM_FUNCTION: "Custom function",
    Ops.UNROLL: "Unroll operation",
    Ops.CONTRACT: "Contract operation",
    Ops.VCAT: "Vector concatenate",
    Ops.PTRCAT: "Pointer concatenate",
}


GRADIENT_RULES = {
    Ops.CAST: "grad_input = grad_output.cast(input_dtype)",
    Ops.RECIPROCAL: "grad_input = -grad_output * output^2",
    Ops.SIN: "grad_input = cos(input) * grad_output",
    Ops.LOG2: "grad_input = grad_output / (input * ln(2))",
    Ops.EXP2: "grad_input = output * grad_output * ln(2)",
    Ops.SQRT: "grad_input = grad_output / (2 * output)",
    Ops.ADD: "grad_input1 = grad_output, grad_input2 = grad_output",
    Ops.MUL: "grad_input1 = input2 * grad_output, grad_input2 = input1 * grad_output",
    Ops.MAX: "grad_input = grad_output where input was max, otherwise distributed equally",
    Ops.POW: "Complex gradient involving both inputs",
    Ops.WHERE: "grad passes through to the selected input",
    Ops.REDUCE_AXIS: "Gradients are broadcasted back to original shape",
    Ops.CONTIGUOUS: "Gradient passes through unchanged",
    Ops.RESHAPE: "Gradient is reshaped back to input shape",
    Ops.EXPAND: "Gradient is summed along expanded dimensions",
    Ops.PAD: "Gradient is shrunk to remove padding",
    Ops.SHRINK: "Gradient is padded with zeros",
    Ops.PERMUTE: "Gradient is permuted using inverse permutation",
    Ops.FLIP: "Gradient is flipped back",
    Ops.COPY: "Gradient is copied back to source device",
    Ops.MULTI: "Gradient is sharded back",
}


def get_op_type(op: Ops) -> OpType:
    if op in GroupOp.Unary:
        return OpType.UNARY
    elif op in GroupOp.Binary:
        return OpType.BINARY
    elif op in GroupOp.Ternary:
        return OpType.TERNARY
    elif op in GroupOp.Movement:
        return OpType.MOVEMENT
    elif op in {Ops.REDUCE_AXIS, Ops.REDUCE, Ops.ALLREDUCE}:
        return OpType.REDUCTION
    elif op in GroupOp.Comparison:
        return OpType.COMPARISON
    elif op in GroupOp.Defines:
        return OpType.DEFINES
    elif op in {Ops.LOAD, Ops.STORE}:
        return OpType.LOAD_STORE
    elif op in {Ops.BARRIER, Ops.RANGE, Ops.IF, Ops.END, Ops.ENDIF}:
        return OpType.CONTROL_FLOW
    elif op in {Ops.BUFFER, Ops.BUFFER_VIEW, Ops.COPY, Ops.MULTI}:
        return OpType.BUFFER
    else:
        return OpType.OTHER


def get_op_category(op: Ops) -> str:
    op_type = get_op_type(op)
    category_map = {
        OpType.UNARY: "Elementwise Unary",
        OpType.BINARY: "Elementwise Binary",
        OpType.TERNARY: "Elementwise Ternary",
        OpType.MOVEMENT: "Shape & Movement",
        OpType.REDUCTION: "Reduction",
        OpType.COMPARISON: "Comparison",
        OpType.DEFINES: "Definitions",
        OpType.LOAD_STORE: "Memory Access",
        OpType.CONTROL_FLOW: "Control Flow",
        OpType.BUFFER: "Buffer Operations",
        OpType.OTHER: "Other",
    }
    return category_map.get(op_type, "Other")


def has_gradient_rule(op: Ops) -> bool:
    patterns = pm_gradient.patterns
    for pattern in patterns:
        if hasattr(pattern[0], 'op') and pattern[0].op == op:
            return True
        elif hasattr(pattern[0], '__iter__'):
            if op in pattern[0]:
                return True
    return op in GRADIENT_RULES


def get_gradient_rule(op: Ops) -> Optional[str]:
    return GRADIENT_RULES.get(op)


def get_example_usage(op: Ops) -> Optional[str]:
    examples = {
        Ops.ADD: "a = Tensor([1, 2, 3])\nb = Tensor([4, 5, 6])\nc = a + b",
        Ops.MUL: "a = Tensor([1, 2, 3])\nb = Tensor([4, 5, 6])\nc = a * b",
        Ops.SUB: "a = Tensor([4, 5, 6])\nb = Tensor([1, 2, 3])\nc = a - b",
        Ops.FDIV: "a = Tensor([4.0, 5.0, 6.0])\nb = Tensor([2.0, 2.0, 2.0])\nc = a / b",
        Ops.POW: "a = Tensor([2, 3, 4])\nb = a.pow(2)",
        Ops.SQRT: "a = Tensor([4.0, 9.0, 16.0])\nb = a.sqrt()",
        Ops.EXP2: "a = Tensor([0, 1, 2, 3])\nb = a.exp2()",
        Ops.LOG2: "a = Tensor([1.0, 2.0, 4.0, 8.0])\nb = a.log2()",
        Ops.SIN: "import math\na = Tensor([0, math.pi/2, math.pi])\nb = a.sin()",
        Ops.RECIPROCAL: "a = Tensor([2.0, 4.0, 8.0])\nb = a.reciprocal()",
        Ops.NEG: "a = Tensor([1, -2, 3])\nb = -a",
        Ops.MAX: "a = Tensor([1, 5, 3])\nb = Tensor([2, 4, 6])\nc = a.maximum(b)",
        Ops.CMPLT: "a = Tensor([1, 2, 3])\nb = Tensor([2, 2, 2])\nc = a < b",
        Ops.CMPNE: "a = Tensor([1, 2, 3])\nb = Tensor([1, 3, 3])\nc = a != b",
        Ops.CMPEQ: "a = Tensor([1, 2, 3])\nb = Tensor([1, 3, 3])\nc = a == b",
        Ops.RESHAPE: "a = Tensor([1, 2, 3, 4, 5, 6])\nb = a.reshape(2, 3)",
        Ops.PERMUTE: "a = Tensor.randn(2, 3, 4)\nb = a.permute(2, 0, 1)",
        Ops.EXPAND: "a = Tensor([1, 2, 3])\nb = a.reshape(1, 3).expand(2, 3)",
        Ops.PAD: "a = Tensor([1, 2, 3])\nb = a.pad((2, 2))",
        Ops.SHRINK: "a = Tensor([1, 2, 3, 4, 5])\nb = a.shrink(((1, 4),))",
        Ops.FLIP: "a = Tensor([1, 2, 3, 4])\nb = a.flip([0])",
        Ops.CAST: "a = Tensor([1, 2, 3])\nb = a.cast(dtypes.float32)",
        Ops.WHERE: "condition = Tensor([True, False, True])\na = Tensor([1, 2, 3])\nb = Tensor([10, 20, 30])\nc = condition.where(a, b)",
        Ops.MULACC: "Equivalent to fused multiply-add: a * b + c",
        Ops.REDUCE_AXIS: "a = Tensor([[1, 2], [3, 4]])\nb = a.sum(axis=0)",
    }
    return examples.get(op)


def get_full_description(op: Ops) -> str:
    base = OP_DESCRIPTIONS.get(op, f"Operator: {op.name}")
    
    additional_info = {
        Ops.ADD: "\n\nThis operator supports broadcasting. The gradient for both inputs is simply the output gradient.",
        Ops.MUL: "\n\nThis operator supports broadcasting. The gradient uses the product rule: d(a*b)/da = b, d(a*b)/db = a.",
        Ops.SUB: "\n\nSubtraction is implemented as addition with negation.",
        Ops.FDIV: "\n\nFloating-point division uses reciprocal multiplication.",
        Ops.POW: "\n\nThe power operator has complex gradients: d(x^y)/dx = y*x^(y-1), d(x^y)/dy = x^y * ln(x).",
        Ops.SQRT: "\n\nGradient: 1/(2*sqrt(x))",
        Ops.EXP2: "\n\nGradient: 2^x * ln(2)",
        Ops.LOG2: "\n\nGradient: 1/(x * ln(2))",
        Ops.SIN: "\n\nGradient: cos(x). Note: tinygrad uses cos(x) = sin(π/2 - x).",
        Ops.RECIPROCAL: "\n\nGradient: -1/x^2",
        Ops.RESHAPE: "\n\nReshape changes the view of the data without moving it. The tensor must be contiguous.",
        Ops.PERMUTE: "\n\nPermute reorders the dimensions. The inverse permutation is used for the gradient.",
        Ops.EXPAND: "\n\nExpand broadcasts a tensor to a larger shape. The gradient sums along expanded dimensions.",
        Ops.PAD: "\n\nPad adds constant values around a tensor. The gradient removes the padding.",
        Ops.SHRINK: "\n\nShrink extracts a slice of the tensor. The gradient pads with zeros.",
        Ops.FLIP: "\n\nFlip reverses the elements along specified dimensions. Gradient is also flipped.",
        Ops.REDUCE_AXIS: "\n\nReduction operations include sum, max, product. Gradients are broadcasted back.",
        Ops.CAST: "\n\nType conversion between dtypes. Not all casts are invertible.",
        Ops.WHERE: "\n\nTernary conditional: condition ? x : y. Gradient passes to the selected input.",
        Ops.MULACC: "\n\nFused multiply-add operation for better performance.",
    }
    
    return base + additional_info.get(op, "")


def build_operator_database() -> dict[int, OperatorInfo]:
    operators = {}
    
    for i, op in enumerate(Ops):
        op_type = get_op_type(op)
        is_diff = op not in {
            Ops.CMPLT, Ops.CMPNE, Ops.CMPEQ, Ops.IF, Ops.ENDIF,
            Ops.RANGE, Ops.BARRIER, Ops.DEVICE, Ops.UNIQUE, Ops.LUNIQUE,
            Ops.DEFINE_VAR, Ops.BIND, Ops.SPECIAL, Ops.DEFINE_LOCAL, Ops.DEFINE_REG,
            Ops.INDEX, Ops.LOAD, Ops.STORE, Ops.BUFFER, Ops.BUFFER_VIEW,
            Ops.CONST, Ops.VCONST, Ops.NOOP, Ops.REWRITE_ERROR
        }
        has_grad = has_gradient_rule(op)
        
        operators[i] = OperatorInfo(
            id=i,
            name=op.name,
            op_type=op_type,
            description=OP_DESCRIPTIONS.get(op, f"Operator: {op.name}"),
            is_differentiable=is_diff,
            params_count=0,
            has_gradient_rule=has_grad,
            gradient_rule=get_gradient_rule(op),
            example_usage=get_example_usage(op),
            category=get_op_category(op),
        )
    
    return operators


def get_operator_detail(op_id: int, operators: dict[int, OperatorInfo]) -> Optional[OperatorDetail]:
    if op_id not in operators:
        return None
    
    op_info = operators[op_id]
    
    op = list(Ops)[op_id]
    op_type = get_op_type(op)
    
    input_shapes = []
    output_shapes = []
    
    if op_type == OpType.UNARY:
        input_shapes = ["(N, D, H, W) or any shape"]
        output_shapes = ["Same as input"]
    elif op_type == OpType.BINARY:
        input_shapes = ["(N, D, H, W)", "(N, D, H, W) or broadcastable"]
        output_shapes = ["Broadcasted shape from inputs"]
    elif op_type == OpType.TERNARY:
        input_shapes = ["Condition: (N, D, H, W)", "Value1: (N, D, H, W)", "Value2: (N, D, H, W)"]
        output_shapes = ["Same as input shape"]
    elif op_type == OpType.MOVEMENT:
        if op == Ops.RESHAPE:
            input_shapes = ["Any shape"]
            output_shapes = ["User-specified shape (must match element count)"]
        elif op == Ops.PERMUTE:
            input_shapes = ["(N, D, H, W)"]
            output_shapes = ["Permuted shape, e.g., (H, W, N, D)"]
        elif op == Ops.EXPAND:
            input_shapes = ["Shape with singleton dimensions"]
            output_shapes = ["Expanded shape"]
        elif op == Ops.PAD:
            input_shapes = ["(N, D, H, W)"]
            output_shapes = ["(N + N_pad, D + D_pad, H + H_pad, W + W_pad)"]
        elif op == Ops.SHRINK:
            input_shapes = ["(N, D, H, W)"]
            output_shapes = ["Sliced shape"]
        elif op == Ops.FLIP:
            input_shapes = ["Any shape"]
            output_shapes = ["Same as input"]
    elif op_type == OpType.REDUCTION:
        input_shapes = ["(N, D, H, W)"]
        output_shapes = ["Reduced shape (specified axes are removed or reduced to 1)"]
    
    dependencies = []
    dependents = []
    
    if op_type in {OpType.UNARY, OpType.BINARY}:
        pass
    
    return OperatorDetail(
        **op_info.model_dump(),
        input_shapes=input_shapes,
        output_shapes=output_shapes,
        dependencies=dependencies,
        dependents=dependents,
        full_description=get_full_description(op),
        code_example=get_example_usage(op),
    )
