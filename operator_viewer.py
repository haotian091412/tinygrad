#!/usr/bin/env python3
"""
TinyGrad Operator Viewer
A Flask-based web interface for exploring tinygrad operators.
"""

import re
import inspect
from typing import List, Dict, Any, Optional
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)


class OperatorRegistry:
    """Registry for tinygrad operators with detailed information."""
    
    def __init__(self):
        self.operators: Dict[str, Dict[str, Any]] = {}
        self._init_categories()
    
    def _init_categories(self):
        """Initialize operator categories."""
        self.categories = {
            "数学运算": [
                "add", "sub", "mul", "div", "pow", "sqrt", "exp", "log", "log2", "log10",
                "sin", "cos", "tan", "asin", "acos", "atan",
                "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
                "abs", "sign", "neg", "reciprocal", "rsqrt",
                "floor", "ceil", "trunc", "round",
                "minimum", "maximum", "clamp", "clip",
                "lerp", "copysign", "logaddexp",
                "mod", "idiv",
                "lshift", "rshift",
                "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_not",
                "eq", "ne", "lt", "gt", "le", "ge",
                "logical_not", "isnan", "isinf", "isfinite", "isclose"
            ],
            "张量变换": [
                "reshape", "view", "permute", "transpose", "flatten", "unflatten",
                "squeeze", "unsqueeze", "expand", "broadcast_to",
                "pad", "shrink", "pad_to", "shrink_to",
                "flip", "roll", "split", "chunk",
                "cat", "stack", "repeat", "repeat_interleave",
                "rearrange", "diag", "diagonal", "meshgrid",
                "unfold"
            ],
            "约简操作": [
                "sum", "max", "min", "mean", "prod",
                "var", "std", "var_mean", "std_mean",
                "any", "all",
                "argmax", "argmin", "argsort",
                "cumsum", "cumprod"
            ],
            "神经网络算子": [
                "dot", "matmul", "linear",
                "conv2d", "conv_transpose2d",
                "batchnorm", "layernorm", "groupnorm", "instancenorm", "rmsnorm",
                "softmax", "log_softmax", "logsumexp",
                "relu", "relu6", "leaky_relu", "elu", "celu", "selu",
                "sigmoid", "tanh", "softsign", "softplus",
                "swish", "silu", "hardswish", "hardsigmoid", "hardtanh",
                "gelu", "quick_gelu", "mish",
                "logsigmoid",
                "normalize",
                "binary_crossentropy", "binary_crossentropy_logits",
                "where", "masked_fill",
                "max_pool2d", "avg_pool2d",
                "embedding"
            ],
            "创建操作": [
                "empty", "empty_like",
                "zeros", "zeros_like",
                "ones", "ones_like",
                "full", "full_like",
                "arange", "linspace", "eye",
                "rand", "randn", "randint", "uniform", "normal",
                "randperm", "rand_like", "randn_like",
                "scaled_uniform", "glorot_uniform",
                "kaiming_uniform", "kaiming_normal"
            ]
        }
    
    def _get_category(self, op_name: str) -> str:
        """Determine the category of an operator."""
        for category, ops in self.categories.items():
            if op_name in ops:
                return category
        return "其他"
    
    def _extract_docstring_info(self, docstring: Optional[str]) -> Dict[str, Any]:
        """Extract useful information from docstring."""
        result = {
            "description": "",
            "example": "",
            "params": []
        }
        
        if not docstring:
            return result
        
        lines = docstring.strip().split('\n')
        
        description_lines = []
        example_lines = []
        in_example = False
        in_code_block = False
        
        for line in lines:
            stripped = line.strip()
            
            if stripped.startswith("```python"):
                in_code_block = True
                continue
            
            if stripped == "```" and in_code_block:
                in_code_block = False
                continue
            
            if in_code_block:
                example_lines.append(line)
                continue
            
            if stripped.startswith("See:") or stripped.startswith("- Paper:"):
                continue
            
            if stripped:
                description_lines.append(stripped)
        
        result["description"] = ' '.join(description_lines)[:500]
        result["example"] = '\n'.join(example_lines)
        
        return result
    
    def _analyze_operator(self, name: str, obj: Any, is_method: bool = True) -> Dict[str, Any]:
        """Analyze a single operator and extract detailed information."""
        try:
            sig = inspect.signature(obj)
            params = []
            for param_name, param in sig.parameters.items():
                if param_name in ('self', 'cls'):
                    continue
                param_info = {
                    "name": param_name,
                    "default": None,
                    "has_default": param.default != inspect.Parameter.empty
                }
                if param.default != inspect.Parameter.empty:
                    param_info["default"] = str(param.default)
                params.append(param_info)
        except (ValueError, TypeError):
            params = []
        
        doc_info = self._extract_docstring_info(inspect.getdoc(obj))
        category = self._get_category(name)
        
        return {
            "name": name,
            "category": category,
            "description": doc_info["description"],
            "example": doc_info["example"],
            "parameters": params,
            "num_params": len(params),
            "supports_gradient": True,
            "input_shapes": ["Variable"],
            "output_shapes": ["Variable"],
            "is_method": is_method
        }
    
    def load_operators(self):
        """Load all operators from tinygrad."""
        from tinygrad.tensor import Tensor
        from tinygrad import nn
        
        tensor_methods = {}
        for name in dir(Tensor):
            if name.startswith('_') and not name.startswith('__'):
                continue
            if name.startswith('__') and name.endswith('__'):
                if name in ['__add__', '__sub__', '__mul__', '__truediv__', '__pow__',
                           '__neg__', '__matmul__', '__lt__', '__gt__', '__le__', '__ge__',
                           '__eq__', '__ne__', '__and__', '__or__', '__xor__',
                           '__lshift__', '__rshift__', '__mod__', '__floordiv__']:
                    try:
                        method = getattr(Tensor, name)
                        clean_name = name.strip('_').replace('__', '')
                        if clean_name not in tensor_methods:
                            tensor_methods[clean_name] = self._analyze_operator(clean_name, method)
                    except Exception:
                        pass
                continue
            
            try:
                attr = getattr(Tensor, name)
                if callable(attr) and not inspect.isclass(attr):
                    tensor_methods[name] = self._analyze_operator(name, attr)
            except Exception:
                continue
        
        nn_classes = {}
        nn_functions = {}
        
        for name in dir(nn):
            if name.startswith('_'):
                continue
            try:
                attr = getattr(nn, name)
                if inspect.isclass(attr):
                    try:
                        sig = inspect.signature(attr.__init__)
                        params = []
                        for param_name, param in sig.parameters.items():
                            if param_name in ('self', 'cls'):
                                continue
                            param_info = {
                                "name": param_name,
                                "default": None,
                                "has_default": param.default != inspect.Parameter.empty
                            }
                            if param.default != inspect.Parameter.empty:
                                param_info["default"] = str(param.default)
                            params.append(param_info)
                        
                        doc_info = self._extract_docstring_info(inspect.getdoc(attr))
                        nn_classes[name] = {
                            "name": name,
                            "category": "神经网络算子",
                            "description": doc_info["description"],
                            "example": doc_info["example"],
                            "parameters": params,
                            "num_params": len(params),
                            "supports_gradient": True,
                            "input_shapes": ["Variable"],
                            "output_shapes": ["Variable"],
                            "is_class": True
                        }
                    except Exception:
                        pass
                elif callable(attr):
                    nn_functions[name] = self._analyze_operator(name, attr, is_method=False)
            except Exception:
                continue
        
        self.operators = {**tensor_methods, **nn_classes, **nn_functions}
        
        for op_name, op_info in self.operators.items():
            if op_info["category"] == "其他":
                for cat, ops_list in self.categories.items():
                    for op in ops_list:
                        if op.lower() in op_name.lower() or op_name.lower() in op.lower():
                            op_info["category"] = cat
                            break
                    if op_info["category"] != "其他":
                        break
        
        print(f"Loaded {len(self.operators)} operators")
    
    def get_all_operators(self) -> List[Dict[str, Any]]:
        """Get all operators as a list."""
        return list(self.operators.values())
    
    def get_operator(self, name: str) -> Optional[Dict[str, Any]]:
        """Get a specific operator by name."""
        return self.operators.get(name)
    
    def search_operators(self, query: str) -> List[Dict[str, Any]]:
        """Search operators by name."""
        query = query.lower()
        return [
            op for op in self.operators.values()
            if query in op["name"].lower() or query in op["description"].lower()
        ]
    
    def filter_by_category(self, category: str) -> List[Dict[str, Any]]:
        """Filter operators by category."""
        return [op for op in self.operators.values() if op["category"] == category]


registry = OperatorRegistry()


@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')


@app.route('/api/operators')
def get_operators():
    """Get all operators with optional filtering."""
    query = request.args.get('search', '').strip()
    category = request.args.get('category', '').strip()
    
    operators = registry.get_all_operators()
    
    if query:
        operators = [
            op for op in operators
            if query.lower() in op["name"].lower() or query.lower() in op["description"].lower()
        ]
    
    if category and category != "全部":
        operators = [op for op in operators if op["category"] == category]
    
    return jsonify({
        "success": True,
        "count": len(operators),
        "operators": operators
    })


@app.route('/api/operators/<name>')
def get_operator_detail(name):
    """Get detailed information about a specific operator."""
    op = registry.get_operator(name)
    
    if op is None:
        return jsonify({
            "success": False,
            "message": f"Operator '{name}' not found"
        }), 404
    
    similar_ops = [
        o for o in registry.get_all_operators()
        if o["category"] == op["category"] and o["name"] != name
    ][:5]
    
    return jsonify({
        "success": True,
        "operator": op,
        "similar_operators": similar_ops
    })


@app.route('/api/categories')
def get_categories():
    """Get all operator categories."""
    categories = ["全部"] + list(registry.categories.keys())
    return jsonify({
        "success": True,
        "categories": categories
    })


def create_app():
    """Create and configure the Flask application."""
    registry.load_operators()
    return app


if __name__ == '__main__':
    create_app()
    print("Starting TinyGrad Operator Viewer on http://localhost:5002")
    app.run(debug=True, host='0.0.0.0', port=5002)
