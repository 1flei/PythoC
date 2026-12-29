#!/usr/bin/env python3
"""
Integration tests for pythoc.meta module.

Tests compile_ast, compile_generated, compile_artifact, and
template-based code generation with actual compilation and execution.

IMPORTANT: All @compile and meta.compile_* calls must happen at module
level before any test function is invoked, to avoid the "Cannot define
new compiled function after native execution has started" error.
"""

import sys
import os
import ast
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from pythoc import compile, effect, i32, i64, meta
from pythoc.session import CompileSession


# ============================================================================
# Setup: All compilation at module level
# ============================================================================

# --- Test 1: compile_ast basic add ---

def _make_add_ast():
    """Build AST for: def add(a, b): return a + b"""
    return ast.FunctionDef(
        name="meta_add",
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg='a'), ast.arg(arg='b')],
            vararg=None, kwonlyargs=[], kw_defaults=[],
            kwarg=None, defaults=[],
        ),
        body=[
            ast.Return(value=ast.BinOp(
                left=ast.Name(id='a', ctx=ast.Load()),
                op=ast.Add(),
                right=ast.Name(id='b', ctx=ast.Load()),
            ))
        ],
        decorator_list=[],
        returns=None,
        lineno=1, col_offset=0,
    )


add_ast = _make_add_ast()
ast.fix_missing_locations(add_ast)

meta_add = meta.compile_ast(
    add_ast,
    param_types={'a': i32, 'b': i32},
    return_type=i32,
    user_globals=globals(),
)

# --- Test 2: compile_generated basic ---

gen_mul = meta.func(
    name="meta_mul",
    params=[("x", i32), ("y", i32)],
    return_type=i32,
    body=[
        ast.Return(value=ast.BinOp(
            left=ast.Name(id='x', ctx=ast.Load()),
            op=ast.Mult(),
            right=ast.Name(id='y', ctx=ast.Load()),
        ))
    ],
)

meta_mul = meta.compile_generated(gen_mul, user_globals=globals())

# --- Test 3: compile_generated sub ---

gen_sub = meta.func(
    name="meta_sub",
    params=[("a", i32), ("b", i32)],
    return_type=i32,
    body=[
        ast.Return(value=ast.BinOp(
            left=ast.Name(id='a', ctx=ast.Load()),
            op=ast.Sub(),
            right=ast.Name(id='b', ctx=ast.Load()),
        ))
    ],
)

meta_sub = meta.compile_generated(gen_sub, user_globals=globals())

# --- Test 4: compile_ast with suffix ---

add_ast_i64 = _make_add_ast()
add_ast_i64.name = "meta_add_typed"
ast.fix_missing_locations(add_ast_i64)

meta_add_i64 = meta.compile_ast(
    add_ast_i64,
    param_types={'a': i64, 'b': i64},
    return_type=i64,
    suffix=i64,
    user_globals=globals(),
)

# --- Test 5 & 6: quote (AST-only, no compilation needed) ---

@meta.quote
def add_expr(x, y):
    return x + y

@meta.quote
def scalar_expr(x, y):
    return x + y

# --- Test 7: quote function-template + with_func_name + compile ---

@meta.quote
def add_template(ret_ty):
    def generated(x, y) -> ret_ty:
        tmp = x + y
        return tmp

# The Fragment's body[0] is the inner FunctionDef; with_func_name renames it.
add_i32_frag = add_template("i32").with_func_name("add_i32")

add_i32_fn = meta.compile_ast(
    add_i32_frag.stmts[0],
    param_types={"x": i32, "y": i32},
    return_type=i32,
    user_globals=globals(),
)

# --- Test 8: meta.func builder + compile ---

def make_doubler():
    body = [
        ast.Return(value=ast.BinOp(
            left=ast.Name(id='n', ctx=ast.Load()),
            op=ast.Add(),
            right=ast.Name(id='n', ctx=ast.Load()),
        ))
    ]
    return meta.func(
        name="meta_double",
        params=[("n", i32)],
        return_type=i32,
        body=body,
    )


gen_double = make_doubler()
meta_double = meta.compile_generated(gen_double, user_globals=globals())

# --- Test 9: artifact helper ordering ---

artifact_helper = meta.func(
    name="meta_artifact_helper",
    params=[("x", i32)],
    return_type=i32,
    body=[
        ast.Return(value=ast.BinOp(
            left=ast.Name(id='x', ctx=ast.Load()),
            op=ast.Add(),
            right=ast.Constant(value=1),
        ))
    ],
)
artifact_primary = meta.func(
    name="meta_artifact_primary",
    params=[("x", i32)],
    return_type=i32,
    body=[
        ast.Return(value=ast.BinOp(
            left=ast.Call(
                func=ast.Name(id='meta_artifact_helper', ctx=ast.Load()),
                args=[ast.Name(id='x', ctx=ast.Load())],
                keywords=[],
            ),
            op=ast.Mult(),
            right=ast.Constant(value=2),
        ))
    ],
)
meta_artifact_primary = meta.compile_artifact(
    meta.artifact(artifact_primary, helpers=(artifact_helper,)),
    user_globals=globals(),
    suffix="helper_order",
)

# --- Test 10: cross-call ---

@compile
def base_add(a: i32, b: i32) -> i32:
    return a + b


cross_call_body = [
    ast.Return(value=ast.Call(
        func=ast.Name(id='base_add', ctx=ast.Load()),
        args=[
            ast.Name(id='x', ctx=ast.Load()),
            ast.Name(id='x', ctx=ast.Load()),
        ],
        keywords=[],
    ))
]

cross_call_ast = ast.FunctionDef(
    name="meta_cross_call",
    args=ast.arguments(
        posonlyargs=[],
        args=[ast.arg(arg='x')],
        vararg=None, kwonlyargs=[], kw_defaults=[],
        kwarg=None, defaults=[],
    ),
    body=cross_call_body,
    decorator_list=[],
    returns=None,
    lineno=1, col_offset=0,
)
ast.fix_missing_locations(cross_call_ast)

meta_cross = meta.compile_ast(
    cross_call_ast,
    param_types={'x': i32},
    return_type=i32,
    user_globals={**globals(), 'base_add': base_add},
)

# --- Test 10: quote function-template with PythoC type bound to ret-ty ---

@meta.quote
def typed_template(T):
    def neg(x) -> T:
        return 0 - x


# Pass i32 directly (PythoC type auto-coerces to Name('i32') + registers global)
neg_frag = typed_template(i32).with_func_name("neg_i32")

neg_i32 = meta.compile_ast(
    neg_frag.stmts[0],
    param_types={"x": i32},
    return_type=i32,
    user_globals=globals(),
)


# --- Test 11: compile_factory basic ---

@meta.compile_factory
def make_adder(offset):
    return meta.func(
        name="adder",
        params=[("x", i32)],
        return_type=i32,
        body=[
            ast.Return(value=ast.BinOp(
                left=ast.Name(id='x', ctx=ast.Load()),
                op=ast.Add(),
                right=ast.Constant(value=offset),
            ))
        ],
    )


# Instantiate factories at module level (before any test execution)
adder_10 = make_adder(10)
adder_20 = make_adder(20)

# --- Test 12: compile_factory cache ---
adder_10_again = make_adder(10)  # Should be cached


# ============================================================================
# Test functions (no compilation, only execution)
# ============================================================================

def test_compile_ast_basic():
    """Test compile_ast with a hand-crafted AST"""
    assert meta_add(10, 20) == 30
    assert meta_add(5, 7) == 12
    assert meta_add(-3, 8) == 5
    print("OK test_compile_ast_basic passed")


def test_compile_generated_basic():
    """Test compile_generated with a GeneratedFunction"""
    assert meta_mul(3, 4) == 12
    assert meta_mul(10, 10) == 100
    assert meta_mul(-2, 5) == -10
    print("OK test_compile_generated_basic passed")


def test_compile_generated_sub():
    """Test compile_generated with subtraction"""
    assert meta_sub(10, 3) == 7
    assert meta_sub(5, 5) == 0
    assert meta_sub(0, 5) == -5
    print("OK test_compile_generated_sub passed")


def test_compile_ast_with_suffix():
    """Test compile_ast with a suffix for specialization"""
    assert meta_add_i64(100, 200) == 300
    assert meta_add_i64(1000000, 2000000) == 3000000
    print("OK test_compile_ast_with_suffix passed")


def test_quote_expr():
    """Test quote: param-based holes with str-as-Name coercion"""
    frag = add_expr("a", "b")
    assert isinstance(frag, meta.Fragment)
    expr = frag.expr
    assert isinstance(expr, ast.BinOp)
    assert isinstance(expr.left, ast.Name)
    assert expr.left.id == "a"
    assert isinstance(expr.right, ast.Name)
    assert expr.right.id == "b"
    print("OK test_quote_expr passed")


def test_quote_expr_scalar():
    """Test that plain scalars auto-lower to ast.Constant"""
    frag = scalar_expr(10, 20)
    expr = frag.expr
    assert isinstance(expr, ast.BinOp)
    assert isinstance(expr.left, ast.Constant)
    assert expr.left.value == 10
    assert isinstance(expr.right, ast.Constant)
    assert expr.right.value == 20
    print("OK test_quote_expr_scalar passed")


def test_quote_func_compile():
    """Test quote_func: type param substitution + with_name + compile"""
    assert add_i32_fn(5, 7) == 12
    assert add_i32_fn(0, 0) == 0
    assert add_i32_fn(-3, 8) == 5
    print("OK test_quote_func_compile passed")


def test_meta_func_builder():
    """Test meta.func() builder creates valid GeneratedFunction"""
    assert meta_double(5) == 10
    assert meta_double(0) == 0
    assert meta_double(-3) == -6
    print("OK test_meta_func_builder passed")


def test_compile_artifact_helpers_precede_primary():
    """Artifact helpers must be available while compiling the primary."""
    assert meta_artifact_primary(4) == 10
    print("OK test_compile_artifact_helpers_precede_primary passed")


def test_cross_call():
    """Test meta-generated function calling a @compile function"""
    assert meta_cross(5) == 10
    assert meta_cross(0) == 0
    assert meta_cross(-7) == -14
    print("OK test_cross_call passed")


def test_quote_func_type_expr():
    """Test quote_func with type_expr() for explicit type binding"""
    assert neg_i32(5) == -5
    assert neg_i32(0) == 0
    assert neg_i32(-3) == 3
    print("OK test_quote_func_type_expr passed")


def test_compile_factory_basic():
    """Test compile_factory produces working compiled functions"""
    assert adder_10(5) == 15
    assert adder_10(0) == 10
    assert adder_10(-3) == 7
    assert adder_20(5) == 25
    assert adder_20(0) == 20
    print("OK test_compile_factory_basic passed")


def test_compile_factory_cache():
    """Test compile_factory caches same-arg results"""
    assert adder_10_again is adder_10
    print("OK test_compile_factory_cache passed")


def test_wrapper_binding_state_split():
    """Compiled wrappers should expose semantic info and binding separately."""
    assert hasattr(meta_add, "_binding")
    assert meta_add._binding is meta_add._state
    assert meta_add._signature is meta_add._func_info
    assert meta_add._func_info.binding_state is meta_add._binding
    assert not hasattr(meta_add._binding, "current_function")
    print("OK test_wrapper_binding_state_split passed")


effect.default(meta_native_number=7)

@meta.compile_factory
def make_number(key):
    return meta.func(
        'number', [], i32, ast.parse('return effect.meta_native_number').body,
        required_globals={'effect': effect})

base = make_number(0)

specialization_seed = make_number(2)

with effect(meta_native_number=41, suffix='meta_native'):
    specialized_seed = specialization_seed.get_effect_specialized(
        'meta_native', {'meta_native_number': 41})
    regenerated_seed = make_number(2)
    overridden = make_number(0)
    overridden_new_key = make_number(1)
    artifact = meta.compile_artifact(meta.artifact(meta.func(
        'artifact_number', [], i32, ast.parse('return effect.meta_native_number').body,
        required_globals={'effect': effect})))

    @compile
    def ordinary_override() -> i32:
        return effect.meta_native_number

def generate_during_lowering():
    return meta.compile_generated(meta.func(
        'generated_during_lowering', [], i32,
        ast.parse('return effect.meta_native_number').body,
        required_globals={'effect': effect}))

with effect(meta_native_number=41, suffix='meta_during_lowering'):
    @compile
    def nested_generation() -> i32:
        return generate_during_lowering()()

@meta.compile_factory()
def make_constant(value):
    return meta.func('session_constant', [], i32, [ast.Return(ast.Constant(value))])

with CompileSession() as first_session:
    first = make_constant(23)

with CompileSession() as second_session:
    second = make_constant(23)


def test_all_entries_use_the_definition_effect():
    assert base() == 7
    assert specialization_seed() == 7
    assert regenerated_seed is specialized_seed
    for function in (overridden, overridden_new_key, artifact, ordinary_override, nested_generation, specialized_seed):
        assert function() == 41
    assert base is not overridden


def test_factory_results_execute_in_their_own_sessions():
    assert first is not second
    for session, function in ((first_session, first), (second_session, second)):
        with session:
            assert function() == 23
            assert function._binding.session is session


# ============================================================================
# Run all tests
# ============================================================================


def test_generated_parameter_cannot_clobber_a_caller_binding():
    from unittest.mock import patch
    from pythoc._inline.exit_rules import ReturnExitRule
    from pythoc._inline.kernel import MetaInlineRequest, expand_inline
    from pythoc._inline.scope_analyzer import ScopeContext

    source = ast.parse('def f(value):\n    return value + 1').body[0]
    request = MetaInlineRequest(
        callee_ast=source, callee_globals={}, call_args=[ast.Constant(4)],
        call_site=ast.parse('f(4)', mode='eval').body,
        caller_context=ScopeContext({'value_inline_7'}),
        exit_rule=ReturnExitRule(result_var='answer'))
    original = ast.dump(source)
    with patch('pythoc.utils.id_generator.get_next_id', return_value=7):
        result = expand_inline(request)
    syntax = ast.parse('def check():\n    value_inline_7 = 99').body[0]
    syntax.body += result.stmts
    syntax.body += ast.parse('return answer * 100 + value_inline_7').body
    with CompileSession():
        check = meta.compile_ast(
            ast.fix_missing_locations(syntax), return_type=i32,
            user_globals=result.required_globals, source_file=__file__,
            suffix='inline_parameter_hygiene')
        assert check() == 599
    assert ast.dump(source) == original


def test_lambda_expansion_uses_normal_return_assignment():
    from pythoc._inline.exit_rules import ReturnExitRule
    from pythoc._inline.kernel import MetaInlineRequest, expand_inline
    from pythoc._inline.scope_analyzer import ScopeContext

    with CompileSession():
        expression = ast.parse('lambda value: value + 1', mode='eval').body
        expanded = expand_inline(MetaInlineRequest(
            expression, {}, [ast.Constant(2)], expression,
            ScopeContext.empty(), ReturnExitRule(result_var='result')))
        syntax = ast.parse('def choose():\n    return result').body[0]
        syntax.body = expanded.stmts + syntax.body
        choose = meta.compile_ast(
            ast.fix_missing_locations(syntax), return_type=i32,
            user_globals=expanded.required_globals, source_file=__file__,
            suffix='lambda_return_assignment')
        assert choose() == 3


if __name__ == '__main__':
    test_compile_ast_basic()
    test_compile_generated_basic()
    test_compile_generated_sub()
    test_compile_ast_with_suffix()
    test_quote_expr()
    test_quote_expr_scalar()
    test_quote_func_compile()
    test_meta_func_builder()
    test_compile_artifact_helpers_precede_primary()
    test_cross_call()
    test_quote_func_type_expr()
    test_compile_factory_basic()
    test_compile_factory_cache()
    test_wrapper_binding_state_split()
    test_all_entries_use_the_definition_effect()
    test_factory_results_execute_in_their_own_sessions()
    test_generated_parameter_cannot_clobber_a_caller_binding()
    test_lambda_expansion_uses_normal_return_assignment()
    print("\nAll meta compile tests passed!")
