"""
Exit point transformation rules

Defines how different exit points (return, yield, etc.) are transformed
during inlining.

All output shapes are expressed as quasi-quote templates; only the
decision logic remains as ordinary Python code.
"""

import ast
import copy
from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, TYPE_CHECKING

from ..meta.template import _compiler_quote, const as meta_const
from ..source import copy_ast_location
from ..utils.ast_targets import iter_rebinding_names, iter_unpack_leaves
from .names import ExpansionNames
from .renaming import ScopedVariableRenamer

if TYPE_CHECKING:
    from .transformers import InlineContext


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------
# Each template captures exactly one output shape.  The templates reference
# compiler intrinsics via the ``__pc_intrinsics`` namespace object which is
# always available in generated code.
#
# Where possible we use a single unified template with ``if True``/``if False``
# guards so that the PythoC compiler (which eliminates constant-condition
# branches at the AST-visit stage) produces exactly the right code without
# any manual list-splicing on the Python side.

@_compiler_quote
def _return_exit_template(has_value, has_label, result_var, value, label, is_void):
    # Unified return-exit template.
    # has_value / has_label are meta.const(True/False); the PythoC compiler
    # eliminates the dead ``if False:`` branches at zero cost.
    if has_value:
        if is_void:
            __pc_intrinsics.check_void_return(value)  # noqa: F821
        else:
            result_var = __pc_intrinsics.move(value)  # noqa: F821
    if has_label:
        __pc_intrinsics.goto_end(label)  # noqa: F821


@_compiler_quote
def _empty_typed_return(is_void):
    if not is_void:
        __pc_intrinsics.require_unreachable("Non-void function requires a return value")  # noqa: F821


class _CheckVoidReturn:
    defer_linear_transfer = True

    def handle_call(self, visitor, func_ref, args, node):
        value, = args
        visitor.builder.check_void_return(value, node)
        return value


class _YieldTypeCoercion:
    """Apply the generator's declared type before binding a consumer target."""

    def handle_call(self, visitor, func_ref, args, node):
        from ..builtin_entities.move import move
        target = visitor.type_resolver.resolve_type_value(args[0], node)
        value = move.handle_type_call(visitor, func_ref, [args[1]], node)
        return visitor.implicit_coercer.coerce(value, target, node)


@_compiler_quote
def _yield_value(typed, annotation, value):
    if typed:
        return __pc_intrinsics.coerce_yield(annotation, value)  # noqa: F821
    if not typed:
        return __pc_intrinsics.move(value)  # noqa: F821


@_compiler_quote
def _yield_exit_template(has_label, no_label, has_value,
                         label_name, target, value, loop_body):
    # Unified yield-exit template.
    # has_label/no_label/has_value are const(True/False).
    # _fold_const_if ensures only the live branch survives.
    if has_label:
        with __pc_intrinsics.label(label_name):  # noqa: F821
            if has_value:
                target = value
            loop_body
    if no_label:
        if has_value:
            target = value
        loop_body


@_compiler_quote
def _yield_binding_scope(bindings, body):
    with bindings:
        body


@_compiler_quote
def _macro_expr(value):
    value


@_compiler_quote
def _goto_begin(label):
    __pc_intrinsics.goto_begin(label)  # noqa: F821


@_compiler_quote
def _goto_end(label):
    __pc_intrinsics.goto_end(label)  # noqa: F821


@_compiler_quote
def _empty_label_block(label_name):
    with __pc_intrinsics.label(label_name):  # noqa: F821
        pass


def _yield_label_operand(name, *, definition):
    operand = ast.Constant(value=name)
    operand._pc_yield_label_definition = definition
    return operand


def copy_loop_body(statements, names):
    """Give each copy fresh local yield labels and keep enclosing targets."""
    body = copy.deepcopy(statements)
    operands = [node for stmt in body for node in ast.walk(stmt)
                if hasattr(node, '_pc_yield_label_definition')]
    renamed = {node.value: names.fresh(node.value) for node in operands
               if node._pc_yield_label_definition}
    for node in operands:
        node.value = renamed.get(node.value, node.value)
    return body


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class ExitPointRule(ABC):
    """
    Abstract rule for transforming exit points (return/yield)

    Different inlining scenarios require different exit point handling:
    - @inline/closure: return -> assignment
    - yield: yield -> loop_var assignment + loop_body
    - macro: return -> direct AST substitution
    """

    @abstractmethod
    def transform_exit(
        self,
        exit_node: ast.stmt,
        context: 'InlineContext'
    ) -> List[ast.stmt]:
        """
        Transform a single exit point into target statements

        Args:
            exit_node: The exit point node (Return, Yield, etc.)
            context: Inline context with renaming information

        Returns:
            List of statements to replace the exit point
        """
        pass

    @abstractmethod
    def get_exit_node_types(self) -> Tuple[type, ...]:
        """
        Return tuple of AST node types that are exit points

        Used by transformer to identify which nodes to transform
        """
        pass

    def _rename(self, node: ast.expr, context: 'InlineContext') -> ast.expr:
        """
        Helper: Apply variable renaming to an expression

        Uses context's rename_map
        """
        if context and hasattr(context, 'rename_map'):
            renamer = VariableRenamer(context.rename_map)
            return renamer.visit(copy.deepcopy(node))
        return copy.deepcopy(node)


# ---------------------------------------------------------------------------
# ReturnExitRule
# ---------------------------------------------------------------------------

class ReturnExitRule(ExitPointRule):
    """
    Transform return statements for @inline and closures

    Transformation using scoped label approach:
        return expr  -->  result_var = move(expr); goto_end("_inline_exit_{id}")

    Multiple returns are handled by:
    1. Each return assigns result and jumps to exit label via goto_end
    2. Inlined body is wrapped in with label("_inline_exit_{id}")

    This uses scoped labels for structured control flow:
    - goto_end exits the label scope cleanly
    - Defers are properly executed on exit
    - No unstructured jumps
    """

    def __init__(self, result_var: Optional[str] = None, exit_label: Optional[str] = None):
        """
        Args:
            result_var: Variable name to store return value
                       If None, return value is discarded
            exit_label: Label name for exit point (set by kernel)
        """
        self.result_var = result_var
        self.exit_label = exit_label
        self.is_void = None

    def get_exit_node_types(self) -> Tuple[type, ...]:
        return (ast.Return,)

    def transform_exit(
        self,
        exit_node: ast.Return,
        context: 'InlineContext'
    ) -> List[ast.stmt]:
        """
        return expr  -->  result_var = move(expr); goto_end("_inline_exit_{id}")

        Uses a single unified template with ``if True``/``if False`` guards.
        The PythoC compiler eliminates dead branches at zero cost.

        Note: We wrap the return value in move() to properly transfer
        ownership of linear types.
        """
        has_value = bool(exit_node.value and self.result_var)
        has_label = bool(self.exit_label)

        if not has_value and not has_label:
            return []

        # Build arguments — unused paths get dummy values that will be
        # dead-code-eliminated by the ``if False:`` guard.
        result_var = (
            ast.Name(id=self.result_var, ctx=ast.Store())
            if has_value else "_unused"
        )
        value = (
            self._rename(exit_node.value, context)
            if has_value else ast.Constant(value=0)
        )
        label = (
            ast.Constant(value=self.exit_label)
            if has_label else ast.Constant(value="_unused")
        )

        statements = [] if has_value else self.check_empty_return()
        statements.extend(_return_exit_template(
            meta_const(has_value), meta_const(has_label), result_var, value, label,
            copy.deepcopy(self.is_void) if self.is_void is not None else meta_const(False),
        ).stmts)
        return statements

    def check_empty_return(self):
        if self.is_void is None:
            return []
        return _empty_typed_return(copy.deepcopy(self.is_void)).stmts


# ---------------------------------------------------------------------------
# YieldExitRule
# ---------------------------------------------------------------------------

class YieldExitRule(ExitPointRule):
    """Run the consumer body at each yield using ordinary target assignment.

    Keep the target tree intact for assignment and expose its leaf paths for
    typed predeclaration. Consumer break and continue become scoped exits.
    """

    def __init__(
        self,
        loop_var: ast.expr,
        loop_body: List[ast.stmt],
        return_type_annotation: Optional[ast.expr] = None,
        after_else_label: Optional[str] = None,
        gen_done_label: Optional[str] = None,
        *, state_machine: bool = False,
    ):
        """
        Args:
            loop_var: Loop variable target (Name or Tuple AST node)
            loop_body: Statements in the for loop body
            return_type_annotation: Return type annotation from function (optional)
            after_else_label: Label name for after-else (if loop body has break)
            gen_done_label: Label name marking generator exhaustion (placed at
                the end of the spliced body, before the consumer's else); a
                ``return`` in the generator body jumps here.
        """
        self.loop_var = loop_var
        self.loop_bindings = tuple(iter_unpack_leaves(self.loop_var))
        for _, target in self.loop_bindings:
            if not isinstance(target, ast.Name):
                from ..logger import logger
                logger.error('A yield loop target must bind a name or unpack a tuple of names',
                             node=target, exc_type=SyntaxError)
        self.loop_body = loop_body
        self.return_type_annotation = return_type_annotation
        self.after_else_label = after_else_label
        self.gen_done_label = gen_done_label
        self.names = ExpansionNames()
        self.names.reserve_ast(loop_var, *loop_body)

        # Check if loop body has break or continue
        self._body_has_break_or_continue = _has_break_or_continue(loop_body)
        # A suspended consumer uses declared state fields for its readable slots.
        self.rebinding_names = () if state_machine else self._find_rebindings()

    def _find_rebindings(self):
        rebindings = dict.fromkeys(iter_rebinding_names(self.loop_var))
        for node in ast.walk(ast.Module(body=self.loop_body, type_ignores=[])):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    rebindings.update(dict.fromkeys(iter_rebinding_names(target)))
        return tuple(rebindings)

    def get_exit_node_types(self) -> Tuple[type, ...]:
        # Yield expressions, plus Return: a return in the generator body ends
        # iteration.  Expr nodes containing Yield are handled specially in
        # visit_Expr.
        return (ast.Yield, ast.Return)

    def transform_exit(
        self,
        exit_node: ast.stmt,
        context: 'InlineContext'
    ) -> List[ast.stmt]:
        """
        yield expr → single template call with const guards.
        return [expr] → (evaluate expr for side effects, then) jump to the
        generator-done label: a return in the generator body exhausts the
        iterator, which is normal loop completion (the consumer's else runs).

        All branching (tuple/simple target, with/without label, with/without
        type conversion) is handled by the unified ``_yield_exit_template``;
        ``_fold_const_if`` eliminates dead branches at instantiation time.
        """
        from ..utils.id_generator import get_next_id

        # return [expr] in the generator body -> exhaust the iterator.
        if isinstance(exit_node, ast.Return):
            stmts: List[ast.stmt] = []
            if exit_node.value is not None:
                # The return value is not observable through a for loop;
                # evaluate it for side effects, then discard.
                value_expr = ast.Expr(value=self._rename(exit_node.value, context))
                copy_ast_location(value_expr, exit_node)
                ast.fix_missing_locations(value_expr)
                stmts.append(value_expr)
            goto = _goto_begin(ast.Constant(value=self.gen_done_label)).stmt
            copy_ast_location(goto, exit_node)
            copy_ast_location(goto.value, exit_node)
            goto.value._pc_producer_return = True
            ast.fix_missing_locations(goto)
            stmts.append(goto)
            return stmts

        # Extract yield value
        if isinstance(exit_node, ast.Expr) and isinstance(exit_node.value, ast.Yield):
            yield_val = exit_node.value.value
        elif isinstance(exit_node, ast.Yield):
            yield_val = exit_node.value
        else:
            return [exit_node]

        has_value = bool(yield_val)
        yield_label = (
            self.names.fresh(f"_yield_{get_next_id()}")
            if self._body_has_break_or_continue else None
        )
        has_label = yield_label is not None

        # Prepare value (apply type conversion if needed, before template)
        if has_value:
            value = self._rename(yield_val, context)
        else:
            value = ast.Constant(value=0)  # dummy, dead-code eliminated

        # Prepare target — works for both Name and Tuple (store position)
        target = copy.deepcopy(self.loop_var) if has_value else "_unused"

        # Prepare loop body (transform break/continue if needed)
        loop_body = copy_loop_body(self.loop_body, self.names)
        if self._body_has_break_or_continue and self.after_else_label:
            loop_body = [
                _transform_break_continue_scoped(stmt, self.after_else_label, yield_label)
                for stmt in loop_body
            ]

        if has_value:
            annotation = self.return_type_annotation
            value = _yield_value(meta_const(annotation is not None),
                                 annotation if annotation is not None else ast.Constant(None),
                                 value).expr

        # Single template call
        result = _yield_exit_template(
            meta_const(has_label), meta_const(not has_label),
            meta_const(has_value),
            _yield_label_operand(yield_label or "_unused", definition=True),
            target, value, loop_body,
        ).stmts

        if self.rebinding_names and not has_label:
            from ..scope_manager import _ScopedBindings
            from .definition_bindings import symbol_expression
            bindings = symbol_expression('_yield_bindings', _ScopedBindings(self.rebinding_names))
            result = _yield_binding_scope(bindings, result).stmts

        for stmt in result:
            copy_ast_location(stmt, exit_node)
            ast.fix_missing_locations(stmt)
        return result


# ---------------------------------------------------------------------------
# MacroExitRule
# ---------------------------------------------------------------------------

class MacroExitRule(ExitPointRule):
    """
    Transform for compile-time macro expansion (future)

    Transformation:
        return expr  -->  expr (direct AST substitution)

    Used for pure compile-time evaluation
    """

    def get_exit_node_types(self) -> Tuple[type, ...]:
        return (ast.Return,)

    def transform_exit(
        self,
        exit_node: ast.Return,
        context: 'InlineContext'
    ) -> List[ast.stmt]:
        """
        return expr  -->  expr (as expression statement)
        """
        if exit_node.value:
            return [_macro_expr(self._rename(exit_node.value, context)).stmt]
        return []


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class VariableRenamer(ScopedVariableRenamer):
    """
    Helper: Rename variables in AST according to rename_map

    Only renames Name nodes, preserves everything else
    """

def _has_break_or_continue(body: List[ast.stmt]) -> bool:
    """Check if body contains any break or continue statement

    Only checks at the current loop level - does NOT recurse into nested loops.

    Args:
        body: List of AST statements

    Returns:
        True if body contains break or continue that would affect current loop
    """
    for stmt in body:
        if isinstance(stmt, (ast.Break, ast.Continue)):
            return True
        # Recursively check control flow statements, but NOT nested loops
        if isinstance(stmt, ast.If):
            if _has_break_or_continue(stmt.body) or _has_break_or_continue(stmt.orelse):
                return True
        elif isinstance(stmt, ast.With):
            if _has_break_or_continue(stmt.body):
                return True
        elif isinstance(stmt, ast.Try):
            if (_has_break_or_continue(stmt.body) or
                _has_break_or_continue(stmt.orelse) or
                _has_break_or_continue(stmt.finalbody)):
                return True
            for handler in stmt.handlers:
                if _has_break_or_continue(handler.body):
                    return True
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                if _has_break_or_continue(case.body):
                    return True
        # Do NOT recurse into For/While - break/continue inside nested loop
        # doesn't affect the outer loop
    return False


def _contains_return(body: List[ast.stmt]) -> bool:
    """Whether a body contains any ``return`` at any nesting depth.

    Used for generator bodies: a return at any depth (including inside
    nested loops) exhausts the iterator, so the generator-done label must
    exist.  ast.walk covers every nested statement list uniformly.
    """
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.Return):
            return True
    return False


def _transform_break_continue_scoped(stmt: ast.stmt, after_else_label: str, yield_label: str) -> ast.stmt:
    """Transform break/continue statements in loop body for yield expansion using scoped labels

    Transforms:
        break    -->  goto_begin(after_else_label)  (skip all remaining yields and else)
        continue -->  goto_end(yield_label)         (exit current yield scope)

    Args:
        stmt: AST statement to transform
        after_else_label: Label name for after-else (break target)
        yield_label: Label name for current yield scope (continue target)

    Returns:
        Transformed statement
    """
    transformer = _BreakContinueTransformer(after_else_label, yield_label)
    return transformer.visit(stmt)


class _BreakContinueTransformer(ast.NodeTransformer):
    """Transform break/continue for yield expansion using scoped labels."""

    def __init__(self, after_else_label: str, yield_label: str, use_scoped: bool = True):
        self.after_else_label = after_else_label
        self.yield_label = yield_label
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
        """Transform break to skip all remaining code

        Uses goto_begin(after_else_label) - forward sibling jump
        """
        if self.loop_depth > 0:
            return node
        return _goto_begin(ast.Constant(value=self.after_else_label)).stmt

    def visit_Continue(self, node: ast.Continue) -> ast.stmt:
        """Transform continue to skip to next yield

        Uses goto_end(yield_label) - exit current yield scope
        """
        if self.loop_depth > 0:
            return node
        return _goto_end(_yield_label_operand(self.yield_label, definition=False)).stmt
