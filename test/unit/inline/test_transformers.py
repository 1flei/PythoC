"""
Tests for AST transformers

Tests body transformation with variable renaming and exit point handling
"""

import ast
import unittest
from pythoc._inline.transformers import InlineBodyTransformer
from pythoc._inline.exit_rules import ReturnExitRule, YieldExitRule
from pythoc._inline._intrinsics import _PC_INTRINSICS


class TestInlineBodyTransformer(unittest.TestCase):
    """Test body transformation"""

    def _parse_body(self, code: str):
        """Helper: Parse function and extract body"""
        tree = ast.parse(code)
        return tree.body[0].body

    def _assert_intrinsic_call(self, call_node: ast.Call, intrinsic_name: str):
        """Assert that call_node.func is __pc_intrinsics.<intrinsic_name>"""
        func = call_node.func
        self.assertIsInstance(func, ast.Attribute,
                              f"Expected Attribute node for intrinsic '{intrinsic_name}', got {type(func).__name__}")
        self.assertEqual(func.attr, intrinsic_name)
        self.assertIsInstance(func.value, ast.Name)
        self.assertIs(func.value._definition_symbol.value, _PC_INTRINSICS)
    
    def test_simple_renaming(self):
        """
        Rename local variables:
        x = 1  -->  x_inline_1 = 1
        return x  -->  result = move(x_inline_1)
        """
        code = """
def f():
    x = 1
    return x
"""
        body = self._parse_body(code)
        rename_map = {'x': 'x_inline_1'}
        rule = ReturnExitRule(result_var='result')
        
        transformer = InlineBodyTransformer(rule, rename_map)
        new_body = transformer.transform(body)
        
        # First statement: x_inline_1 = 1
        assign = new_body[0]
        self.assertIsInstance(assign, ast.Assign)
        self.assertEqual(assign.targets[0].id, 'x_inline_1')
        
        # Second statement: result = move(x_inline_1) (return transformed with move wrapper)
        result_assign = new_body[1]
        self.assertIsInstance(result_assign, ast.Assign)
        self.assertEqual(result_assign.targets[0].id, 'result')
        # Value is wrapped in move() for linear type support
        self.assertIsInstance(result_assign.value, ast.Call)
        self._assert_intrinsic_call(result_assign.value, 'move')
        self.assertEqual(result_assign.value.args[0].id, 'x_inline_1')
    
    def test_no_renaming_for_params(self):
        """
        Parameters not in rename_map stay unchanged:
        return a + b  -->  result = move(a + b)
        """
        code = """
def f():
    return a + b
"""
        body = self._parse_body(code)
        rename_map = {}  # No renaming
        rule = ReturnExitRule(result_var='result')
        
        transformer = InlineBodyTransformer(rule, rename_map)
        new_body = transformer.transform(body)
        
        # result = move(a + b)
        assign = new_body[0]
        # Value is wrapped in move() for linear type support
        self.assertIsInstance(assign.value, ast.Call)
        self._assert_intrinsic_call(assign.value, 'move')
        # The argument to move() is the BinOp
        binop = assign.value.args[0]
        self.assertIsInstance(binop, ast.BinOp)
        self.assertEqual(binop.left.id, 'a')
        self.assertEqual(binop.right.id, 'b')
    
    def test_partial_renaming(self):
        """
        Rename only locals, not params/captures:
        return a + local_var
        
        With rename_map = {'local_var': 'local_var_inline_1'}
        -->  result = move(a + local_var_inline_1)
        """
        code = """
def f():
    return a + local_var
"""
        body = self._parse_body(code)
        rename_map = {'local_var': 'local_var_inline_1'}
        rule = ReturnExitRule(result_var='result')
        
        transformer = InlineBodyTransformer(rule, rename_map)
        new_body = transformer.transform(body)
        
        # result = move(a + local_var_inline_1)
        assign = new_body[0]
        # Value is wrapped in move() for linear type support
        self.assertIsInstance(assign.value, ast.Call)
        self._assert_intrinsic_call(assign.value, 'move')
        # The argument to move() is the BinOp
        binop = assign.value.args[0]
        self.assertEqual(binop.left.id, 'a')  # Not renamed
        self.assertEqual(binop.right.id, 'local_var_inline_1')  # Renamed
    
    def test_while_loop_transformation(self):
        """
        Transform while loop body:
        while x < 10:
            x = x + 1
            
        With rename_map = {'x': 'x_inline_1'}
        """
        code = """
def f():
    while x < 10:
        x = x + 1
"""
        body = self._parse_body(code)
        rename_map = {'x': 'x_inline_1'}
        rule = ReturnExitRule()
        
        transformer = InlineBodyTransformer(rule, rename_map)
        new_body = transformer.transform(body)
        
        # while x_inline_1 < 10:
        while_stmt = new_body[0]
        self.assertIsInstance(while_stmt, ast.While)
        self.assertEqual(while_stmt.test.left.id, 'x_inline_1')
        
        # Body: x_inline_1 = x_inline_1 + 1
        assign = while_stmt.body[0]
        self.assertEqual(assign.targets[0].id, 'x_inline_1')
        self.assertEqual(assign.value.left.id, 'x_inline_1')
    
    def test_if_statement_transformation(self):
        """
        Transform if statement:
        if x > 0:
            y = x
        else:
            y = 0
            
        With rename_map = {'x': 'x_i1', 'y': 'y_i1'}
        """
        code = """
def f():
    if x > 0:
        y = x
    else:
        y = 0
"""
        body = self._parse_body(code)
        rename_map = {'x': 'x_i1', 'y': 'y_i1'}
        rule = ReturnExitRule()
        
        transformer = InlineBodyTransformer(rule, rename_map)
        new_body = transformer.transform(body)
        
        # if x_i1 > 0:
        if_stmt = new_body[0]
        self.assertIsInstance(if_stmt, ast.If)
        self.assertEqual(if_stmt.test.left.id, 'x_i1')
        
        # Then: y_i1 = x_i1
        then_assign = if_stmt.body[0]
        self.assertEqual(then_assign.targets[0].id, 'y_i1')
        self.assertEqual(then_assign.value.id, 'x_i1')
        
        # Else: y_i1 = 0
        else_assign = if_stmt.orelse[0]
        self.assertEqual(else_assign.targets[0].id, 'y_i1')
    
    def test_for_loop_transformation(self):
        """
        Transform for loop:
        for i in items:
            process(i)
            
        With rename_map = {'i': 'i_inline_1'}
        """
        code = """
def f():
    for i in items:
        process(i)
"""
        body = self._parse_body(code)
        rename_map = {'i': 'i_inline_1'}
        rule = ReturnExitRule()
        
        transformer = InlineBodyTransformer(rule, rename_map)
        new_body = transformer.transform(body)
        
        # for i_inline_1 in items:
        for_stmt = new_body[0]
        self.assertIsInstance(for_stmt, ast.For)
        self.assertEqual(for_stmt.target.id, 'i_inline_1')
        
        # Body: process(i_inline_1)
        call = for_stmt.body[0]
        self.assertEqual(call.value.args[0].id, 'i_inline_1')
    
    def test_return_exit_transformation(self):
        """
        Transform return with ReturnExitRule (unified template):
        return x + 1  -->  result = move(x + 1); goto_end("exit_label")
        """
        code = """
def f():
    return x + 1
"""
        body = self._parse_body(code)
        rename_map = {}
        rule = ReturnExitRule(result_var='result', exit_label='_inline_exit_test')
        
        transformer = InlineBodyTransformer(rule, rename_map)
        new_body = transformer.transform(body)
        
        # result = move(x + 1); goto_end("_inline_exit_test")
        self.assertEqual(len(new_body), 2)
        assign = new_body[0]
        self.assertIsInstance(assign, ast.Assign)
        self.assertEqual(assign.targets[0].id, 'result')
        # Second statement is goto_end call (scoped label)
        goto_expr = new_body[1]
        self.assertIsInstance(goto_expr, ast.Expr)
        self.assertIsInstance(goto_expr.value, ast.Call)
        self._assert_intrinsic_call(goto_expr.value, 'goto_end')
        self.assertEqual(goto_expr.value.args[0].value, '_inline_exit_test')
    
    def test_yield_exit_transformation(self):
        """Each consumer runs in its own scope even without break or continue."""
        body = self._parse_body("def f():\n    yield i\n    yield j")
        rule = YieldExitRule(loop_var=ast.Name(id='loop_var', ctx=ast.Store()),
                             loop_body=ast.parse("x = x + 1").body)
        scopes = InlineBodyTransformer(rule, {}).transform(body)

        self.assertEqual(len(scopes), 2)
        labels = set()
        for scope, source in zip(scopes, ('i', 'j')):
            self.assertIsInstance(scope, ast.With)
            label = scope.items[0].context_expr
            self._assert_intrinsic_call(label, 'label')
            labels.add(label.args[0].value)
            assign, consumer = scope.body
            self.assertEqual(assign.targets[0].id, 'loop_var')
            self._assert_intrinsic_call(assign.value, 'move')
            self.assertEqual(assign.value.args[0].id, source)
            self.assertEqual(consumer.targets[0].id, 'x')
        self.assertEqual(len(labels), 2)

    def test_nested_loops_own_only_exits_in_their_body(self):
        consumer = ast.parse("""
while active:
    break
else:
    continue
for item in items:
    continue
else:
    break
""").body
        rule = YieldExitRule(ast.Name(id='value', ctx=ast.Store()), consumer)
        scopes = InlineBodyTransformer(rule, {}).transform(ast.parse("yield 1\nyield 2").body)
        for scope in scopes:
            _, inner_while, inner_for = scope.body
            self.assertIsInstance(inner_while.body[0], ast.Break)
            self.assertIsInstance(inner_for.body[0], ast.Continue)
            resume = inner_while.orelse[0].value
            stop = inner_for.orelse[0].value
            self._assert_intrinsic_call(resume, 'goto_end')
            self._assert_intrinsic_call(stop, 'goto_begin')
            self.assertEqual(resume.args[0].value, scope.items[0].context_expr.args[0].value)
            self.assertEqual(stop.args[0].value, rule.loop_exits.break_target)

    def test_multiple_returns(self):
        """
        Transform multiple returns:
        if cond:
            return a
        else:
            return b
            
        Both returns should be transformed with move() wrapper
        """
        code = """
def f():
    if cond:
        return a
    else:
        return b
"""
        body = self._parse_body(code)
        rename_map = {}
        rule = ReturnExitRule(result_var='result')
        
        transformer = InlineBodyTransformer(rule, rename_map)
        new_body = transformer.transform(body)
        
        # if cond:
        if_stmt = new_body[0]
        
        # Then: result = move(a)
        then_assign = if_stmt.body[0]
        self.assertEqual(then_assign.targets[0].id, 'result')
        # Value is wrapped in move() for linear type support
        self.assertIsInstance(then_assign.value, ast.Call)
        self._assert_intrinsic_call(then_assign.value, 'move')
        self.assertEqual(then_assign.value.args[0].id, 'a')

        # Else: result = move(b)
        else_assign = if_stmt.orelse[0]
        self.assertEqual(else_assign.targets[0].id, 'result')
        # Value is wrapped in move() for linear type support
        self.assertIsInstance(else_assign.value, ast.Call)
        self._assert_intrinsic_call(else_assign.value, 'move')
        self.assertEqual(else_assign.value.args[0].id, 'b')
    
    def test_nested_structures(self):
        """
        Transform nested control structures:
        while cond:
            if test:
                x = 1
            else:
                x = 2
                
        With rename_map = {'x': 'x_i1'}
        """
        code = """
def f():
    while cond:
        if test:
            x = 1
        else:
            x = 2
"""
        body = self._parse_body(code)
        rename_map = {'x': 'x_i1'}
        rule = ReturnExitRule()
        
        transformer = InlineBodyTransformer(rule, rename_map)
        new_body = transformer.transform(body)
        
        # while cond:
        while_stmt = new_body[0]
        
        # if test:
        if_stmt = while_stmt.body[0]
        
        # Then: x_i1 = 1
        then_assign = if_stmt.body[0]
        self.assertEqual(then_assign.targets[0].id, 'x_i1')
        
        # Else: x_i1 = 2
        else_assign = if_stmt.orelse[0]
        self.assertEqual(else_assign.targets[0].id, 'x_i1')

    def test_nested_function_definition_transformation(self):
        """
        Rename nested function names and captured variables without rewriting
        the nested function's return statement into inline exit handling.
        """
        code = """
def f():
    def helper():
        return captured
"""
        body = self._parse_body(code)
        rename_map = {
            'helper': 'helper_inline_1',
            'captured': 'captured_inline_1',
        }
        rule = ReturnExitRule(result_var='result')

        transformer = InlineBodyTransformer(rule, rename_map)
        new_body = transformer.transform(body)

        nested_func = new_body[0]
        self.assertIsInstance(nested_func, ast.FunctionDef)
        self.assertEqual(nested_func.name, 'helper_inline_1')

        nested_return = nested_func.body[0]
        self.assertIsInstance(nested_return, ast.Return)
        self.assertEqual(nested_return.value.id, 'captured_inline_1')


if __name__ == '__main__':
    unittest.main()
