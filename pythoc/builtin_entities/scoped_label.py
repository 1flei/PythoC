"""
Scoped goto/label intrinsics for structured control flow

with label("name"):    - Define a scoped label
    goto("name")       - Jump to beginning of label scope
    goto_end("name")   - Jump to end of label scope

Key properties:
1. Labels define scopes (via with statement)
2. Visibility rules:
   - goto: Can target self, ancestors, siblings, uncles
   - goto_end: Can ONLY target self and ancestors (must be inside target)
3. Defer execution follows parent_scope_depth model:
   - Both goto and goto_end exit to target's parent depth
   - Execute defers for all scopes being exited

This is a thin facade: validation and argument extraction only.
All business logic lives in scope_manager (label/goto orchestration)
and control_flow_builder (IR lowering, PendingGoto).
"""
import ast
from .base import BuiltinFunction
from .types import i8, ptr, void
from ..valueref import ensure_ir, wrap_value
from ..logger import logger


class label(BuiltinFunction):
    """label("name") - Scoped label context manager

    Used with 'with' statement to define a scoped label:

        with label("loop"):
            # code here can use goto("loop") or goto_end("loop")
            pass

    The label creates two IR blocks:
    - begin_block: target for goto (at 'with' level)
    - end_block: target for goto_end (inside body)
    """

    @classmethod
    def get_name(cls) -> str:
        return 'label'

    @classmethod
    def handle_type_call(cls, visitor, func_ref, args, node: ast.Call):
        """Handle label("name") call - returns context manager marker."""
        if len(args) != 1:
            logger.error("label() takes exactly 1 argument (label name)",
                        node=node, exc_type=TypeError)

        label_arg = args[0]

        if not label_arg.is_python_value():
            logger.error("label() argument must be a string literal",
                        node=node, exc_type=TypeError)

        label_name = label_arg.get_python_value()
        if not isinstance(label_name, str):
            logger.error(f"label() argument must be a string, got {type(label_name).__name__}",
                        node=node, exc_type=TypeError)

        return wrap_value(('__scoped_label__', label_name), kind='python', type_hint=void)

    @classmethod
    def enter_label_scope(cls, visitor, label_name: str, node: ast.With):
        """Called by visit_With to set up the label scope."""
        return visitor.scope_manager.create_label_scope(
            label_name, visitor._get_cf_builder(), node)

    @classmethod
    def exit_label_scope(cls, visitor, ctx):
        """Called by visit_With to clean up the label scope."""
        visitor.scope_manager.exit_label_scope(ctx, visitor._get_cf_builder())


class goto(BuiltinFunction):
    """goto("name") - Jump to beginning of label scope

    Can target self, ancestors, siblings, and uncles.
    Executes defers for all scopes being exited.
    """

    @classmethod
    def get_name(cls) -> str:
        return 'goto'

    @classmethod
    def handle_type_call(cls, visitor, func_ref, args, node: ast.Call):
        """Handle goto("name") call."""
        if len(args) != 1:
            logger.error("goto() takes exactly 1 argument (label name)",
                        node=node, exc_type=TypeError)

        label_arg = args[0]

        if not label_arg.is_python_value():
            logger.error("goto() argument must be a string literal",
                        node=node, exc_type=TypeError)

        label_name = label_arg.get_python_value()
        if not isinstance(label_name, str):
            logger.error(f"goto() argument must be a string, got {type(label_name).__name__}",
                        node=node, exc_type=TypeError)

        cf = visitor._get_cf_builder()

        if cf.is_terminated():
            return wrap_value(None, kind='python', type_hint=void)

        sm = visitor.scope_manager
        ctx = sm.find_label(label_name)

        if ctx is not None:
            sm.resolve_backward_goto(ctx, cf)
        else:
            sm.register_forward_goto(label_name, cf, node, is_goto_end=False)

        return wrap_value(None, kind='python', type_hint=void)


# Public alias: "goto" jumps to label start; "goto_begin" reads better
# next to "goto_end" at call sites.
goto_begin = goto


class goto_end(BuiltinFunction):
    """goto_end("name") - Jump to end of label scope

    Can ONLY target self and ancestors (must be inside the label).
    Executes defers for all scopes being exited.
    """

    @classmethod
    def get_name(cls) -> str:
        return 'goto_end'

    @classmethod
    def handle_type_call(cls, visitor, func_ref, args, node: ast.Call):
        """Handle goto_end("name") call."""
        if len(args) != 1:
            logger.error("goto_end() takes exactly 1 argument (label name)",
                        node=node, exc_type=TypeError)

        label_arg = args[0]

        if not label_arg.is_python_value():
            logger.error("goto_end() argument must be a string literal",
                        node=node, exc_type=TypeError)

        label_name = label_arg.get_python_value()
        if not isinstance(label_name, str):
            logger.error(f"goto_end() argument must be a string, got {type(label_name).__name__}",
                        node=node, exc_type=TypeError)

        cf = visitor._get_cf_builder()

        if cf.is_terminated():
            return wrap_value(None, kind='python', type_hint=void)

        sm = visitor.scope_manager
        ctx = sm.find_label_for_end(label_name)
        if ctx is None:
            logger.error(f"goto_end: label '{label_name}' not visible. "
                        f"goto_end can only target self or ancestors (must be inside the label).",
                        node=node, exc_type=SyntaxError)

        sm.resolve_backward_goto_end(ctx, cf)

        return wrap_value(None, kind='python', type_hint=void)


class _label_address(BuiltinFunction):
    """Produce a constant relocation for the entry of a native label."""

    require_entry = False

    @classmethod
    def get_name(cls) -> str:
        return '_label_address'

    @classmethod
    def handle_type_call(cls, visitor, func_ref, args, node: ast.Call):
        if (len(args) != 1 or not args[0].is_python_value()
                or not isinstance(args[0].get_python_value(), str)):
            logger.error(f"{cls.get_name()}() needs a label name",
                         node=node, exc_type=TypeError)
        if visitor.current_function is None:
            logger.error("Taking a label address requires a compiled function",
                         node=node, exc_type=SyntaxError)
        name = args[0].get_python_value()
        value = visitor._get_cf_builder()._block_entry_address(name, node, cls.require_entry)
        return wrap_value(value, kind='pointer', type_hint=ptr[i8])


class _label_begin_address(_label_address):
    """Materialize the address of a block entered before this expression."""

    require_entry = True

    @classmethod
    def get_name(cls) -> str:
        return '_label_begin_address'


class _indirect_goto(BuiltinFunction):
    """Branch by address to a declared set of visible, same-depth labels."""

    @classmethod
    def get_name(cls) -> str:
        return '_indirect_goto'

    @classmethod
    def handle_type_call(cls, visitor, func_ref, args, node: ast.Call):
        if len(args) < 2 or not args[0].is_pointer_typed():
            logger.error("_indirect_goto() needs a pointer and destination labels",
                         node=node, exc_type=TypeError)
        address = ensure_ir(args[0])
        sm = visitor.scope_manager
        destinations = []
        names = set()
        parent_depth = None
        for argument in args[1:]:
            if not argument.is_python_value() or not isinstance(argument.get_python_value(), str):
                logger.error("Indirect destination must be a label name",
                             node=node, exc_type=TypeError)
            name = argument.get_python_value()
            ctx = sm.find_label(name)
            if ctx is None:
                logger.error(f"Indirect destination {name!r} is not a visible label",
                             node=node, exc_type=SyntaxError)
            if parent_depth is not None and parent_depth != ctx.parent_scope_depth:
                logger.error("Indirect destinations must share an enclosing scope depth",
                             node=node, exc_type=SyntaxError)
            parent_depth = ctx.parent_scope_depth
            if name not in names:
                names.add(name)
                destinations.append(ctx.begin_block)
        cf = visitor._get_cf_builder()
        if sm.emit_defers_to_depth(parent_depth, cf):
            cf.indirect_branch(address, destinations)
        return wrap_value(None, kind='python', type_hint=void)
