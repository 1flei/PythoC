"""Object-level attributes and assembly for native definition owners."""

import sys

from llvmlite import ir
from llvmlite.ir.values import _escape_string

from ..decorators.alias import _definition_target
from ..ir_helpers import retain_native_definition
from ..llvm_extensions import _NativeFunctionAttributes
from ..logger import logger
from ..source import SourceLocation
from ..target_layout import target_machine_identity


def definition_properties(target, *, alignment=None, section=None, used=False,
                          target_features=''):
    node = SourceLocation.from_frame(sys._getframe(1))
    manager, group, symbol = _definition_target(target, node)
    properties = (alignment, section, used, target_features)
    manager.register_object_directive(group, 'definition_properties', symbol, properties, node)


def apply_definition_properties(module, name, properties, node):
    alignment, section, used, target_features = properties
    value = module.globals.get(name)
    if isinstance(value, ir.GlobalVariable) and value.initializer is not None:
        if alignment is not None:
            value.align = alignment
    elif isinstance(value, ir.Function) and not value.is_declaration:
        if target_features:
            features = ','.join(filter(None, (target_machine_identity()[1], target_features)))
            value.attributes = _NativeFunctionAttributes(
                value.attributes, {'target-features': features})
    else:
        logger.error(f'Object properties require a definition of {name!r}',
                     node=node, exc_type=ValueError)
    if section is not None:
        value.section = _escape_string(section)
    if used:
        retain_native_definition(value)


def module_asm(text):
    """Register literal assembly in the source file's native group."""
    from ..build.output_manager import get_output_manager
    from ..decorators.compile import get_compiler
    from ..utils import get_build_paths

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
    manager, group, symbol = _definition_target(resolver, node)
    manager.register_object_directive(
        group, 'indirect_functions', name, (symbol, linkage, visibility), node)
