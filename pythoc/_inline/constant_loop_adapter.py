"""
Constant Loop Unroll Adapter

Transforms compile-time constant loops into repeated AST blocks.
This allows defer and other scope-based features to work correctly.

Example:
    for i in [1, 2, 3]:
        defer(cleanup)
        if i >= limit:
            break
        body

Transforms to:
    with label("_const_loop_0"):
        i = _iter_val_0  # Reference to pre-registered variable
        defer(cleanup)
        if i >= limit:
            goto_begin("_const_loop_exit_0")  # break
        body
    with label("_const_loop_1"):
        i = _iter_val_1
        ...

Key design:
- Iteration values are pre-registered as variables (like function parameters)
- AST references these variables by Name, not by embedding constants
- This is consistent with how ClosureAdapter handles parameters
"""

import ast
import copy
from typing import List, Optional, Any, Tuple, Dict, TYPE_CHECKING
from dataclasses import dataclass

from ..utils.id_generator import get_next_id
from ..logger import logger
from ..valueref import ValueRef, wrap_python_constant
from ..context import VariableInfo
from ..meta.template import _compiler_quote, const as meta_const
from ..source import copy_ast_location
from ..utils.ast_targets import iter_unpack_leaves
from ._intrinsics import _PC_INTRINSICS
from .exit_rules import _empty_label_block, _goto_begin, _goto_end, copy_loop_body
from .names import visitor_expansion_names

if TYPE_CHECKING:
    from ..ast_visitor.visitor_impl import LLVMIRVisitor


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

@_compiler_quote
def _const_iter_block(label_name, binding, body):
    # One unrolled iteration: labeled scope with binding + transformed body.
    with __pc_intrinsics.label(label_name):  # noqa: F821
        binding
        body


@_compiler_quote
def _const_loop(has_else, has_after_else_label,
                iter_blocks, else_clause,
                after_else_label_block, exit_label_block):
    # Unified constant-loop template.
    # has_else / has_after_else_label are const(True/False); dead branches
    # are folded away at template instantiation time.
    iter_blocks
    if has_else:
        else_clause
    if has_after_else_label:
        after_else_label_block
    exit_label_block


@dataclass
class ConstantLoopResult:
    """Result of constant loop transformation"""
    stmts: List[ast.stmt]  # Transformed statements
    exit_label: str        # Label for break target (after loop)
    after_else_label: Optional[str]  # Label after else clause (if has else)
    iter_var_names: List[str]  # Names of registered iteration value variables
    required_globals: Dict[str, Any]  # Globals needed for visiting stmts


class ConstantLoopAdapter:
    """
    Adapter for constant loop unrolling via AST transformation
    
    Transforms for loops over compile-time constant iterables into
    repeated scope blocks, allowing defer and other scope-based
    features to work correctly.
    
    Key design principle:
    - Iteration values are pre-registered as variables in var_registry
    - AST uses Name nodes to reference these variables
    - This is consistent with ClosureAdapter's parameter handling
    """
    
    def __init__(self, visitor: 'LLVMIRVisitor'):
        """
        Args:
            visitor: The ASTVisitor instance (for var_registry access)
        """
        self.visitor = visitor
    
    def transform_constant_loop(
        self,
        for_node: ast.For,
        iterable: Any
    ) -> ConstantLoopResult:
        """
        Transform a constant for loop into repeated scope blocks.

        Uses a single unified template call — all conditional logic (has_else,
        has_after_else_label) is encoded as ``const(True/False)`` guards that
        are folded away at template instantiation time.
        """
        elements = list(iterable)
        iterable_syntax = for_node.iter
        element_nodes = None
        if (isinstance(iterable_syntax, (ast.List, ast.Tuple))
                and len(iterable_syntax.elts) == len(elements)
                and not any(isinstance(element, ast.Starred) for element in iterable_syntax.elts)):
            element_nodes = iterable_syntax.elts
        required_globals = {'__pc_intrinsics': _PC_INTRINSICS}
        names = visitor_expansion_names(self.visitor)
        names.reserve_ast(for_node)

        loop_id = get_next_id()
        exit_label = names.fresh(f"_const_loop_exit_{loop_id}")

        body_has_break = _has_break_in_body(for_node.body)
        body_has_continue = _has_continue_in_body(for_node.body)

        has_else = bool(for_node.orelse and len(for_node.orelse) > 0)
        after_else_label = (
            names.fresh(f"_const_loop_after_else_{loop_id}")
            if has_else and body_has_break else None
        )
        break_target = after_else_label if after_else_label else exit_label

        # Pre-register iteration value variables
        iter_var_names = []
        if elements:
            iter_value_vars = self._register_iteration_values(elements, loop_id)
            iter_var_names = list(iter_value_vars.values())

        # Build per-iteration fragments
        target = copy.deepcopy(for_node.target)
        for _, leaf in iter_unpack_leaves(target):
            if isinstance(leaf, ast.Name):
                previous = self.visitor.scope_manager.lookup_variable(leaf.id)
                if previous is not None and previous.source == 'yield_target':
                    leaf._pc_rebind = True
        iter_block_frags = []
        for i, _element in enumerate(elements):
            iter_label = names.fresh(f"_const_loop_iter_{loop_id}_{i}")
            transformed_body = self._transform_body(
                for_node.body, break_target, iter_label,
                body_has_break, body_has_continue)
            binding = ast.Assign(
                targets=[copy.deepcopy(target)],
                value=ast.Name(id=iter_value_vars[i], ctx=ast.Load()),
            )
            copy_ast_location(binding, element_nodes[i] if element_nodes is not None else for_node)
            iter_block_frags.append(
                _const_iter_block(
                    ast.Constant(value=iter_label),
                    binding,
                    transformed_body,
                )
            )

        # Final label
        final_label = after_else_label if after_else_label else exit_label

        # Single template call — zero manual stmts splicing
        result_frag = _const_loop(
            meta_const(has_else),
            meta_const(after_else_label is not None),
            iter_block_frags,                          # list[Fragment] -> splice
            copy.deepcopy(for_node.orelse) if has_else else [],
            _empty_label_block(ast.Constant(value=after_else_label or "_unused")),
            _empty_label_block(ast.Constant(value=exit_label)),
        )

        return ConstantLoopResult(
            result_frag.stmts, exit_label, after_else_label,
            iter_var_names, required_globals)
    
    def _register_iteration_values(
        self, 
        elements: List[Any], 
        loop_id: int
    ) -> Dict[int, str]:
        """
        Pre-register all iteration values as variables
        
        Similar to how ClosureAdapter creates arg temps.
        
        Returns:
            Dict mapping iteration index to variable name
        """
        iter_vars = {}
        
        for i, element in enumerate(elements):
            var_name = self.visitor.expansion_names.fresh(f"_iter_val_{loop_id}_{i}")
            
            # Convert element to ValueRef if needed
            value_ref = self._element_to_valueref(element)
            
            # Register in var_registry (no alloca, pure value reference)
            var_info = VariableInfo(
                name=var_name,
                value_ref=value_ref,
                alloca=None,  # No alloca - pure value
                source="const_loop_iter_val",
                is_parameter=False
            )
            self.visitor.scope_manager.declare_variable(var_info, allow_shadow=False)
            
            iter_vars[i] = var_name
        
        return iter_vars
    
    def _element_to_valueref(self, element: Any) -> ValueRef:
        """Convert iteration element to ValueRef"""
        # The loop binding transfers this value. Retain its owner and field path.
        if isinstance(element, ValueRef):
            return element.clone(var_name=None)
        
        return wrap_python_constant(element)
    
    def _transform_body(
        self,
        body: List[ast.stmt],
        break_target: str,
        continue_target: str,
        body_has_break: bool,
        body_has_continue: bool
    ) -> List[ast.stmt]:
        """Deep-copy + transform break/continue in loop body."""
        body = copy_loop_body(body, self.visitor.expansion_names)
        if not body_has_break and not body_has_continue:
            return body
        transformer = _BreakContinueTransformer(break_target, continue_target)
        return [transformer.visit(s) for s in body]


class _BreakContinueTransformer(ast.NodeTransformer):
    """Transform break/continue for constant loop unroll"""
    
    def __init__(self, break_target: str, continue_target: str):
        self.break_target = break_target
        self.continue_target = continue_target
        self.loop_depth = 0  # Track nested loop depth
    
    def visit_For(self, node: ast.For) -> ast.For:
        """Don't transform break/continue inside nested for loops"""
        self.loop_depth += 1
        result = self.generic_visit(node)
        self.loop_depth -= 1
        return result
    
    def visit_While(self, node: ast.While) -> ast.While:
        """Don't transform break/continue inside nested while loops"""
        self.loop_depth += 1
        result = self.generic_visit(node)
        self.loop_depth -= 1
        return result
    
    def visit_Break(self, node: ast.Break) -> ast.stmt:
        """Transform break to goto_begin(break_target)"""
        if self.loop_depth > 0:
            return node

        goto_call = _goto_begin(ast.Constant(value=self.break_target)).stmt
        ast.copy_location(goto_call, node)
        return goto_call
    
    def visit_Continue(self, node: ast.Continue) -> ast.stmt:
        """Transform continue to goto_end(continue_target)"""
        if self.loop_depth > 0:
            return node

        goto_call = _goto_end(ast.Constant(value=self.continue_target)).stmt
        ast.copy_location(goto_call, node)
        return goto_call


def _has_break_in_body(body: List[ast.stmt]) -> bool:
    """Check if body contains break (not in nested loops)"""
    for stmt in body:
        if isinstance(stmt, ast.Break):
            return True
        if isinstance(stmt, ast.If):
            if _has_break_in_body(stmt.body) or _has_break_in_body(stmt.orelse):
                return True
        elif isinstance(stmt, ast.With):
            if _has_break_in_body(stmt.body):
                return True
        elif isinstance(stmt, ast.Try):
            if (_has_break_in_body(stmt.body) or 
                _has_break_in_body(stmt.orelse) or
                _has_break_in_body(stmt.finalbody)):
                return True
            for handler in stmt.handlers:
                if _has_break_in_body(handler.body):
                    return True
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                if _has_break_in_body(case.body):
                    return True
        # Don't recurse into For/While
    return False


def _has_continue_in_body(body: List[ast.stmt]) -> bool:
    """Check if body contains continue (not in nested loops)"""
    for stmt in body:
        if isinstance(stmt, ast.Continue):
            return True
        if isinstance(stmt, ast.If):
            if _has_continue_in_body(stmt.body) or _has_continue_in_body(stmt.orelse):
                return True
        elif isinstance(stmt, ast.With):
            if _has_continue_in_body(stmt.body):
                return True
        elif isinstance(stmt, ast.Try):
            if (_has_continue_in_body(stmt.body) or 
                _has_continue_in_body(stmt.orelse) or
                _has_continue_in_body(stmt.finalbody)):
                return True
            for handler in stmt.handlers:
                if _has_continue_in_body(handler.body):
                    return True
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                if _has_continue_in_body(case.body):
                    return True
        # Don't recurse into For/While
    return False
