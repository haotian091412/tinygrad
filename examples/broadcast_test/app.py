#!/usr/bin/env python3
from __future__ import annotations

import json
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse
from typing import Any

import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.uop.ops import _broadcast_shape, _align_left

PREDEFINED_TEST_CASES = [
    {
        "id": "scalar_1d",
        "name": "标量广播到 1D",
        "description": "标量 + [1, 2, 3]",
        "category": "scalar",
        "shape_a": [],
        "shape_b": [3],
        "operation": "add"
    },
    {
        "id": "scalar_2d",
        "name": "标量广播到 2D",
        "description": "标量 + [[1, 2], [3, 4]]",
        "category": "scalar",
        "shape_a": [],
        "shape_b": [2, 3],
        "operation": "add"
    },
    {
        "id": "scalar_3d",
        "name": "标量广播到 3D",
        "description": "标量 + 3D 张量 [2, 3, 4]",
        "category": "scalar",
        "shape_a": [],
        "shape_b": [2, 3, 4],
        "operation": "add"
    },
    {
        "id": "basic_1d_to_2d",
        "name": "1D 广播到 2D",
        "description": "[3] + [2, 3]",
        "category": "basic",
        "shape_a": [3],
        "shape_b": [2, 3],
        "operation": "add"
    },
    {
        "id": "basic_1d_to_3d",
        "name": "1D 广播到 3D",
        "description": "[4] + [2, 3, 4]",
        "category": "basic",
        "shape_a": [4],
        "shape_b": [2, 3, 4],
        "operation": "add"
    },
    {
        "id": "basic_2d_to_3d",
        "name": "2D 广播到 3D",
        "description": "[3, 4] + [2, 3, 4]",
        "category": "basic",
        "shape_a": [3, 4],
        "shape_b": [2, 3, 4],
        "operation": "add"
    },
    {
        "id": "singleton_2d",
        "name": "单例维广播 (2D)",
        "description": "[3, 1] + [1, 4]",
        "category": "singleton",
        "shape_a": [3, 1],
        "shape_b": [1, 4],
        "operation": "add"
    },
    {
        "id": "singleton_3d",
        "name": "单例维广播 (3D)",
        "description": "[2, 1, 4] + [1, 3, 1]",
        "category": "singleton",
        "shape_a": [2, 1, 4],
        "shape_b": [1, 3, 1],
        "operation": "add"
    },
    {
        "id": "singleton_mixed",
        "name": "混合单例维",
        "description": "[1, 3, 1] + [2, 1, 4]",
        "category": "singleton",
        "shape_a": [1, 3, 1],
        "shape_b": [2, 1, 4],
        "operation": "add"
    },
    {
        "id": "empty_0d",
        "name": "空维 (0D)",
        "description": "[] + []",
        "category": "edge",
        "shape_a": [],
        "shape_b": [],
        "operation": "add"
    },
    {
        "id": "empty_1d",
        "name": "空维 (1D 空数组)",
        "description": "[0] + [0]",
        "category": "edge",
        "shape_a": [0],
        "shape_b": [0],
        "operation": "add"
    },
    {
        "id": "empty_2d",
        "name": "空维 (2D 空数组)",
        "description": "[0, 3] + [0, 3]",
        "category": "edge",
        "shape_a": [0, 3],
        "shape_b": [0, 3],
        "operation": "add"
    },
    {
        "id": "empty_broadcast",
        "name": "空维广播",
        "description": "[1, 0] + [0, 1]",
        "category": "edge",
        "shape_a": [1, 0],
        "shape_b": [0, 1],
        "operation": "add"
    },
    {
        "id": "incompatible_1",
        "name": "不兼容 shape (基本)",
        "description": "[3] + [4]",
        "category": "invalid",
        "shape_a": [3],
        "shape_b": [4],
        "operation": "add"
    },
    {
        "id": "incompatible_2",
        "name": "不兼容 shape (2D)",
        "description": "[2, 3] + [2, 4]",
        "category": "invalid",
        "shape_a": [2, 3],
        "shape_b": [2, 4],
        "operation": "add"
    },
    {
        "id": "incompatible_3",
        "name": "不兼容 shape (3D)",
        "description": "[2, 3, 4] + [2, 4, 4]",
        "category": "invalid",
        "shape_a": [2, 3, 4],
        "shape_b": [2, 4, 4],
        "operation": "add"
    },
    {
        "id": "complex_1",
        "name": "复杂广播 1",
        "description": "[2, 3, 4] + [4]",
        "category": "complex",
        "shape_a": [2, 3, 4],
        "shape_b": [4],
        "operation": "add"
    },
    {
        "id": "complex_2",
        "name": "复杂广播 2",
        "description": "[2, 3, 4] + [3, 1]",
        "category": "complex",
        "shape_a": [2, 3, 4],
        "shape_b": [3, 1],
        "operation": "add"
    },
    {
        "id": "complex_3",
        "name": "复杂广播 3",
        "description": "[2, 1, 4] + [3, 1]",
        "category": "complex",
        "shape_a": [2, 1, 4],
        "shape_b": [3, 1],
        "operation": "add"
    },
    {
        "id": "multiply_basic",
        "name": "乘法广播",
        "description": "[2, 3] * [3]",
        "category": "basic",
        "shape_a": [2, 3],
        "shape_b": [3],
        "operation": "mul"
    },
    {
        "id": "subtract_broadcast",
        "name": "减法广播",
        "description": "[2, 3, 4] - [1, 4]",
        "category": "basic",
        "shape_a": [2, 3, 4],
        "shape_b": [1, 4],
        "operation": "sub"
    }
]

def create_tensor(shape: list[int], value: float = 1.0) -> Tensor:
    if not shape:
        return Tensor(value)
    total = 1
    for s in shape:
        total *= s
    data = [float(i) for i in range(total)]
    return Tensor(data).reshape(tuple(shape))

def create_numpy_array(shape: list[int], value: float = 1.0) -> np.ndarray:
    if not shape:
        return np.array(value)
    total = 1
    for s in shape:
        total *= s
    data = np.arange(total, dtype=np.float32)
    return data.reshape(tuple(shape))

def perform_operation(tensor_a: Tensor, tensor_b: Tensor, operation: str) -> Tensor:
    if operation == "add":
        return tensor_a + tensor_b
    elif operation == "sub":
        return tensor_a - tensor_b
    elif operation == "mul":
        return tensor_a * tensor_b
    elif operation == "div":
        return tensor_a / (tensor_b + 1e-10)
    else:
        return tensor_a + tensor_b

def perform_numpy_operation(arr_a: np.ndarray, arr_b: np.ndarray, operation: str) -> np.ndarray:
    if operation == "add":
        return arr_a + arr_b
    elif operation == "sub":
        return arr_a - arr_b
    elif operation == "mul":
        return arr_a * arr_b
    elif operation == "div":
        return arr_a / (arr_b + 1e-10)
    else:
        return arr_a + arr_b

def run_test(shape_a: list[int], shape_b: list[int], operation: str = "add") -> dict[str, Any]:
    result = {
        "shape_a": shape_a,
        "shape_b": shape_b,
        "operation": operation,
        "tinygrad": {
            "success": False,
            "result_shape": None,
            "result_strides": None,
            "error": None,
            "error_type": None
        },
        "numpy": {
            "success": False,
            "result_shape": None,
            "result_strides": None,
            "error": None,
            "error_type": None
        },
        "consistent": False,
        "broadcast_shape": None
    }
    
    try:
        aligned_a, aligned_b = _align_left(tuple(shape_a), tuple(shape_b))
        result["broadcast_shape"] = list(_broadcast_shape(tuple(shape_a), tuple(shape_b)))
        result["aligned_shape_a"] = list(aligned_a)
        result["aligned_shape_b"] = list(aligned_b)
    except Exception as e:
        result["broadcast_shape_calc_error"] = str(e)
    
    try:
        tensor_a = create_tensor(shape_a)
        tensor_b = create_tensor(shape_b)
        
        result_tensor = perform_operation(tensor_a, tensor_b, operation)
        result_np = result_tensor.numpy()
        
        result["tinygrad"]["success"] = True
        result["tinygrad"]["result_shape"] = list(result_tensor.shape)
        result["tinygrad"]["result_dtype"] = str(result_tensor.dtype)
        
        if hasattr(result_np, 'strides'):
            result["tinygrad"]["result_strides"] = list(result_np.strides)
        else:
            result["tinygrad"]["result_strides"] = []
        
        if result_np.ndim > 0 and result_np.size > 0:
            result["tinygrad"]["sample_values"] = result_np.flatten()[:5].tolist()
        else:
            result["tinygrad"]["sample_values"] = []
            
    except Exception as e:
        result["tinygrad"]["success"] = False
        result["tinygrad"]["error"] = str(e)
        result["tinygrad"]["error_type"] = type(e).__name__
        result["tinygrad"]["traceback"] = traceback.format_exc()
    
    try:
        arr_a = create_numpy_array(shape_a)
        arr_b = create_numpy_array(shape_b)
        
        result_np = perform_numpy_operation(arr_a, arr_b, operation)
        
        result["numpy"]["success"] = True
        result["numpy"]["result_shape"] = list(result_np.shape)
        result["numpy"]["result_dtype"] = str(result_np.dtype)
        
        if hasattr(result_np, 'strides'):
            result["numpy"]["result_strides"] = list(result_np.strides)
        else:
            result["numpy"]["result_strides"] = []
        
        if result_np.ndim > 0 and result_np.size > 0:
            result["numpy"]["sample_values"] = result_np.flatten()[:5].tolist()
        else:
            result["numpy"]["sample_values"] = []
            
    except Exception as e:
        result["numpy"]["success"] = False
        result["numpy"]["error"] = str(e)
        result["numpy"]["error_type"] = type(e).__name__
        result["numpy"]["traceback"] = traceback.format_exc()
    
    if result["tinygrad"]["success"] and result["numpy"]["success"]:
        result["consistent"] = (
            result["tinygrad"]["result_shape"] == result["numpy"]["result_shape"]
        )
    elif not result["tinygrad"]["success"] and not result["numpy"]["success"]:
        result["consistent"] = (
            result["tinygrad"]["error_type"] == result["numpy"]["error_type"]
        )
    else:
        result["consistent"] = False
    
    return result

def run_all_tests() -> dict[str, Any]:
    results = []
    stats = {
        "total": len(PREDEFINED_TEST_CASES),
        "tinygrad_success": 0,
        "tinygrad_fail": 0,
        "numpy_success": 0,
        "numpy_fail": 0,
        "consistent": 0,
        "inconsistent": 0,
        "categories": {},
        "error_types": {
            "tinygrad": {},
            "numpy": {}
        }
    }
    
    for test_case in PREDEFINED_TEST_CASES:
        result = run_test(
            test_case["shape_a"],
            test_case["shape_b"],
            test_case["operation"]
        )
        result["test_case"] = test_case
        results.append(result)
        
        category = test_case["category"]
        if category not in stats["categories"]:
            stats["categories"][category] = {
                "total": 0,
                "success": 0,
                "fail": 0
            }
        stats["categories"][category]["total"] += 1
        
        if result["tinygrad"]["success"]:
            stats["tinygrad_success"] += 1
            stats["categories"][category]["success"] += 1
        else:
            stats["tinygrad_fail"] += 1
            stats["categories"][category]["fail"] += 1
            err_type = result["tinygrad"]["error_type"] or "Unknown"
            stats["error_types"]["tinygrad"][err_type] = stats["error_types"]["tinygrad"].get(err_type, 0) + 1
        
        if result["numpy"]["success"]:
            stats["numpy_success"] += 1
        else:
            stats["numpy_fail"] += 1
            err_type = result["numpy"]["error_type"] or "Unknown"
            stats["error_types"]["numpy"][err_type] = stats["error_types"]["numpy"].get(err_type, 0) + 1
        
        if result["consistent"]:
            stats["consistent"] += 1
        else:
            stats["inconsistent"] += 1
    
    return {
        "results": results,
        "stats": stats,
        "test_cases": PREDEFINED_TEST_CASES
    }

class BroadcastTestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass
    
    def do_GET(self):
        parsed = urlparse(self.path)
        
        if parsed.path == "/":
            self.send_file("index.html", "text/html")
        elif parsed.path == "/index.html":
            self.send_file("index.html", "text/html")
        elif parsed.path == "/test_cases":
            self.send_json({
                "test_cases": PREDEFINED_TEST_CASES,
                "categories": list(set(tc["category"] for tc in PREDEFINED_TEST_CASES))
            })
        elif parsed.path == "/run_all":
            self.send_json(run_all_tests())
        else:
            self.send_error(404)
    
    def do_POST(self):
        parsed = urlparse(self.path)
        content_length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(content_length)
        
        try:
            data = json.loads(body.decode('utf-8'))
        except json.JSONDecodeError:
            self.send_error(400, "Invalid JSON")
            return
        
        if parsed.path == "/run_test":
            shape_a = data.get("shape_a", [])
            shape_b = data.get("shape_b", [])
            operation = data.get("operation", "add")
            
            if not isinstance(shape_a, list) or not isinstance(shape_b, list):
                self.send_error(400, "Invalid shape format")
                return
            
            try:
                result = run_test(shape_a, shape_b, operation)
                self.send_json(result)
            except Exception as e:
                self.send_json({
                    "error": str(e),
                    "traceback": traceback.format_exc()
                }, status_code=500)
        else:
            self.send_error(404)
    
    def send_file(self, filename: str, content_type: str):
        import os
        filepath = os.path.join(os.path.dirname(__file__), filename)
        try:
            with open(filepath, 'rb') as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        except FileNotFoundError:
            self.send_error(404)
    
    def send_json(self, data: dict[str, Any], status_code: int = 200):
        content = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(content)

def main():
    import os
    port = int(os.environ.get("PORT", 5000))
    server = HTTPServer(('0.0.0.0', port), BroadcastTestHandler)
    print(f"*** 广播机制测试平台已启动 ***")
    print(f"访问地址: http://localhost:{port}")
    print(f"API 端点:")
    print(f"  GET  /test_cases  - 获取所有预定义测试用例")
    print(f"  POST /run_test    - 运行单个测试 (需要 shape_a, shape_b, operation)")
    print(f"  GET  /run_all     - 运行所有预定义测试用例")
    print(f"按 Ctrl+C 停止服务器")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务器已停止")
        server.shutdown()

if __name__ == "__main__":
    main()
