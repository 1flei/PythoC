"""Additional linker names for concrete PythoC definitions."""

import sys

from ..logger import logger
from ..source import SourceLocation


def _definition_target(target, node):
    from ..build.output_manager import get_output_manager
    from ..callable_lowering import _get_binding
    from ..context import FunctionBindingState
    from ..builtin_entities.pc_literal import pc_literal
    from .class_statics import _StaticMemberSymbol, _register_static_definition, _static_symbol

    storage = target._symbol_origin if isinstance(target, pc_literal) else None
    if isinstance(storage, _StaticMemberSymbol):
        owner, member = storage.owner, storage.member
        spec = owner._static_members.get(member)
        if spec is None or getattr(owner, '_static_is_decl', False):
            logger.error('Native definition requires a class static definition',
                         node=node, exc_type=TypeError)
        target_name = _static_symbol(owner, member)
        binding = None
    else:
        binding = _get_binding(target)
        if not isinstance(binding, FunctionBindingState) or binding.is_template:
            logger.error('Native definition requires a compiled function or class static definition',
                         node=node, exc_type=TypeError)
        target_name = binding.actual_func_name

    if binding is None:
        pc_type, initializer = spec
        group_key = _register_static_definition(owner, member, pc_type, initializer, node)
        manager = get_output_manager()
    else:
        group_key = binding.group_key
        manager = binding.session.output_manager

    return manager, group_key, target_name


def alias_global(name, target, *, linkage=None, visibility=None, used=False):
    """Register an exact linker name for a compiled function or class static."""
    from ..ir_helpers import validate_func_linkage, validate_symbol_visibility
    node = SourceLocation.from_frame(sys._getframe(1))
    if not isinstance(name, str) or not name or '\0' in name:
        logger.error('Global alias name must be a nonempty string without NUL',
                     node=node, exc_type=TypeError)
    linkage = validate_func_linkage(linkage, node)
    visibility = validate_symbol_visibility(visibility, node)

    manager, group_key, target_name = _definition_target(target, node)
    if name == target_name:
        logger.error(f'Global alias {name!r} duplicates its target name',
                     node=node, exc_type=ValueError)
    manager.register_global_alias(
        group_key, name, target_name, linkage, visibility, node, used=used,
    )
