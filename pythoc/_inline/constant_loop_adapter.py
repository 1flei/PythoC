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
            goto_begin("_for_after_else")  # break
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
from typing import List, Optional, Any, Dict, TYPE_CHECKING
from dataclasses import dataclass

from ..utils.id_generator import get_next_id
from ..valueref import ValueRef, wrap_python_constant
from ..context import VariableInfo
from ..meta.template import _compiler_quote
from ..source import copy_ast_location
from ..utils.ast_targets import iter_unpack_leaves
from ._intrinsics import _PC_INTRINSICS
from .exit_rules import LoopExits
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


@dataclass
class ConstantLoopResult:
    """Result of constant loop transformation"""
    stmts: List[ast.stmt]  # Transformed statements
    exit_label: Optional[str]  # Break skips the loop else clause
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
        """Expand iterations, leaving the else clause to the loop visitor."""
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
        exits = LoopExits()

        # Pre-register iteration value variables
        iter_value_vars = self._register_iteration_values(elements, loop_id)
        iter_var_names = list(iter_value_vars.values())

        # Build per-iteration fragments
        target = copy.deepcopy(for_node.target)
        for _, leaf in iter_unpack_leaves(target):
            if isinstance(leaf, ast.Name):
                previous = self.visitor.scope_manager.lookup_variable(leaf.id)
                if previous is not None and previous.source == 'yield_target':
                    leaf._pc_rebind = True
        blocks = []
        for i, _element in enumerate(elements):
            iter_label = names.fresh(f"_const_loop_iter_{loop_id}_{i}")
            transformed_body = exits.copy_body(for_node.body, names, iter_label)
            binding = ast.Assign(
                targets=[copy.deepcopy(target)],
                value=ast.Name(id=iter_value_vars[i], ctx=ast.Load()),
            )
            copy_ast_location(binding, element_nodes[i] if element_nodes is not None else for_node)
            blocks.append(_const_iter_block(
                ast.Constant(value=iter_label), binding, transformed_body,
            ).stmt)

        return ConstantLoopResult(blocks, exits.break_target, iter_var_names, required_globals)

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
