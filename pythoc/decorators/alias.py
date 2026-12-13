"""Additional linker names for concrete PythoC definitions."""

from hashlib import sha256
import sys

from ..logger import logger
from ..source import SourceLocation
from .extern import ExternGlobal


class _AliasedGlobal(ExternGlobal):
    """A data symbol with a known native definition."""

    def __init__(self, name, pc_type, group_key, weak, visibility, bridge):
        super().__init__(pc_type, name, lib='', weak=weak, visibility=visibility)
        self._definition_group = group_key
        self._bridge = bridge

    def lower_to_module(self, visitor, binding_name=None, node=None):
        from ..build.deps import get_dependency_tracker

        group_key = visitor.current_group_key
        if group_key != self._definition_group:
            if group_key is not None:
                tracker = get_dependency_tracker()
                tracker.record_group_dependency(group_key, self._definition_group, 'data_ref')
                tracker.record_group_dependency(group_key, self._definition_group, 'source_embed')
            if self._bridge is not None:
                return self._bridge.lower_to_module(visitor, node=node)
        return super().lower_to_module(visitor, binding_name=binding_name, node=node)

    def _ctypes_binding(self):
        from ..build.output_manager import get_output_manager
        from ..native_executor import get_multi_so_executor

        group = get_output_manager().get_group(self._definition_group)
        get_multi_so_executor().load_group(group['source_file'], group['so_file'])
        if self._bridge is not None:
            return self._bridge._ctypes_binding()
        return super()._ctypes_binding()

    def _capture_key(self):
        bridge_name = self._bridge.c_name if self._bridge is not None else None
        return (self._definition_group, self.c_name, self.weak, self.visibility, bridge_name)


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
        pc_type = None

    return manager, group_key, target_name, pc_type


def _is_source_only(target):
    from ..builtin_entities.pc_literal import pc_literal
    from ..session import CompileSession
    from .class_statics import _StaticMemberSymbol

    session = CompileSession.current()
    if not session.source_only_definitions:
        return False
    storage = target._symbol_origin if isinstance(target, pc_literal) else None
    if isinstance(storage, _StaticMemberSymbol):
        return session.is_source_only(storage.owner, storage.member)
    return session.is_source_only(target)


def alias_global(name, target, *, linkage=None, visibility=None, used=False):
    """Register an exact linker name and return a binding for a data alias."""
    from ..ir_helpers import validate_func_linkage, validate_symbol_visibility
    node = SourceLocation.from_frame(sys._getframe(1))
    if not isinstance(name, str) or not name or '\0' in name:
        logger.error('Global alias name must be a nonempty string without NUL',
                     node=node, exc_type=TypeError)
    linkage = validate_func_linkage(linkage, node)
    visibility = validate_symbol_visibility(visibility, node)
    if _is_source_only(target):
        return None

    manager, group_key, target_name, pc_type = _definition_target(target, node)
    if name == target_name:
        logger.error(f'Global alias {name!r} duplicates its target name',
                     node=node, exc_type=ValueError)
    manager.register_global_alias(
        group_key, name, target_name, linkage, visibility, node, used=used,
    )
    if pc_type is None:
        return None

    weak = linkage in ('weak', 'weak_odr', 'linkonce_odr')
    bridge = None
    if linkage == 'internal':
        from ..config import config

        # JIT groups are loaded as separate DSOs. Standalone builds link the
        # objects together and can keep the cross-group symbol hidden.
        bridge_visibility = None if config._emit_storage_readers else 'hidden'
        identity = repr((group_key, target_name)).encode()
        bridge_name = '_pythoc_data_' + sha256(identity).hexdigest()[:24]
        manager.register_global_alias(group_key, bridge_name, target_name, None,
                                      bridge_visibility, node)
        bridge = ExternGlobal(pc_type, bridge_name, lib='', visibility=bridge_visibility)
    binding = _AliasedGlobal(name, pc_type, group_key, weak, visibility, bridge)
    if linkage == 'internal':
        manager.register_internal_data_alias(group_key, name, binding)
    return binding
