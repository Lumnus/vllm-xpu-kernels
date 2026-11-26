# SPDX-License-Identifier: Apache-2.0
"""Under XPUGraph capture flash_attn_varlen_func refuses a call that passes no
preallocated ``out`` (the capture guard), before any kernel runs. Every
attention call in a test that captures (run_with_xpu_graph, torch.xpu.graph or
XPUGraph) therefore passes ``out``; otherwise the captured arm tests the guard
instead of the kernel. CPU only: reads the test sources."""

import ast
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = [
    "test_flash_attn_varlen_func.py",
    "test_flash_attn_int8_kv.py",
    "test_xpu_graph_capture_safe.py",
]


def _captures(node):
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id == "run_with_xpu_graph":
            return True
        if isinstance(sub, ast.Attribute) and sub.attr in ("graph",
                                                           "XPUGraph"):
            return True
    return False


def _calls_without_out(node):
    for sub in ast.walk(node):
        if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
                and sub.func.id == "flash_attn_varlen_func"
                # a **kwargs splat may carry out; the call is not judged here
                and not any(kw.arg in ("out", None) for kw in sub.keywords)):
            yield sub.lineno


@pytest.mark.parametrize("name", FILES)
def test_captured_attention_calls_pass_out(name):
    with open(os.path.join(HERE, name)) as f:
        tree = ast.parse(f.read())
    missing = [
        f"{node.name}:{line}" for node in tree.body
        if isinstance(node, ast.FunctionDef) and _captures(node)
        for line in _calls_without_out(node)
    ]
    assert not missing, (
        f"{name}: flash_attn_varlen_func without out= in a capturing test "
        f"(the capture guard raises before the kernel): {missing}")
