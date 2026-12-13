"""Object-level attributes and assembly for native definition owners."""

import sys

from llvmlite import ir
from ..decorators.alias import _definition_target, _is_source_only
from ..ir_helpers import set_native_definition_properties
from ..logger import logger
from ..source import SourceLocation


def definition_properties(target, *, alignment=None, section=None, used=False,
                          target_features=''):
    if _is_source_only(target):
        return
    node = SourceLocation.from_frame(sys._getframe(1))
    if alignment is not None and (
        type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1)
    ):
        logger.error('Native definition alignment must be a positive power of two',
                     node=node, exc_type=ValueError)
    manager, group, symbol, _ = _definition_target(target, node)
    properties = (alignment, section, used, target_features)
    manager.register_object_directive(group, 'definition_properties', symbol, properties, node)


def apply_definition_properties(module, name, properties, node):
    alignment, section, used, target_features = properties
    value = module.globals.get(name)
    if isinstance(value, ir.GlobalVariable) and value.initializer is not None:
        if target_features:
            logger.error('Target features require a function definition',
                         node=node, exc_type=TypeError)
    elif not isinstance(value, ir.Function) or value.is_declaration:
        logger.error(f'Object properties require a definition of {name!r}',
                     node=node, exc_type=ValueError)
    set_native_definition_properties(value, alignment, section, used, target_features)


def module_asm(text):
    """Register literal assembly in the source file's native group."""
    from ..build.output_manager import get_output_manager
    from ..decorators.compile import get_compiler
    from ..utils.path_utils import get_build_paths

    frame = sys._getframe(1)
    node = SourceLocation.from_frame(frame)
    filename = frame.f_code.co_filename
    key = (filename, None, None, None)
    _, ir_file, obj_file, so_file = get_build_paths(filename)
    manager = get_output_manager()
    group = manager.get_or_create_group(
        key, get_compiler(filename, {}), ir_file, obj_file, so_file, filename)
    index = len(group.get('module_assembly', ()))
    manager.register_object_directive(key, 'module_assembly', index, text, node)



def indirect_function(name, resolver, *, linkage=None, visibility=None):
    from ..ir_helpers import validate_func_linkage, validate_symbol_visibility

    node = SourceLocation.from_frame(sys._getframe(1))
    linkage = validate_func_linkage(linkage, node)
    visibility = validate_symbol_visibility(visibility, node)
    manager, group, symbol, _ = _definition_target(resolver, node)
    manager.register_global_alias(group, name, symbol, linkage, visibility, node, indirect=True)
