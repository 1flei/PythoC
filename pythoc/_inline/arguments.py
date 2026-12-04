"""Bridge evaluated values to syntax without replaying source arguments."""

import ast
import copy
from typing import Iterable

from ..context import VariableInfo
from ..logger import logger
from ..valueref import ValueRef
from .names import visitor_expansion_names


def bind_argument_values(visitor, values: Iterable[ValueRef]) -> list[str]:
    """Expose values under fresh names, retaining existing CFG ownership.

    Expanded parameter bindings perform the ownership transfer. These names
    are aliases, not new resources. Bare AST nodes are a protocol error;
    explicit syntax carriers must arrive inside a Python-valued ValueRef.
    """
    values = tuple(values)
    if any(not isinstance(value, ValueRef) for value in values):
        raise TypeError('AST expansion requires evaluated call arguments (ValueRef)')
    allocator = visitor_expansion_names(visitor)
    names = []
    for value in values:
        name = allocator.fresh('_arg_inline')
        info = VariableInfo(
            name=name, value_ref=value, alloca=None,
            source='inline_arg_temp', is_parameter=False,
        )
        visitor.scope_manager.declare_variable(info, allow_shadow=False)
        names.append(name)
    return names


def bind_evaluated_call(visitor, values, node):
    """Replace a source call's arguments with aliases to normalized values."""
    names = bind_argument_values(visitor, values)
    bound = copy.copy(node)
    bound.args = [ast.copy_location(ast.Name(id=name, ctx=ast.Load()), node)
                  for name in names]
    bound.keywords = []
    return bound


def bind_inline_call_args(visitor, signature, positional, keywords, node):
    """Bind parameters, then prepare the values of untyped inline collectors."""
    from ..call_normalization import bind_call_args

    bound = bind_call_args(signature, positional, keywords, node, visitor=visitor)
    collectors = signature['value_collectors']
    for index, name in enumerate(signature['param_names']):
        if name in collectors:
            bound[index] = _materialize_collected_argument(visitor, bound[index], node)
    return bound


def _materialize_collected_argument(visitor, value, node):
    """Give a runtime argument its own storage inside an inline carrier."""
    from ..builtin_entities.types import void
    from ..literal_protocol import (
        get_mapping_entries, get_sequence_elements, is_pc_dict_type,
        is_pc_list_type, is_pc_tuple_type, rebuild_mapping_carrier,
        rebuild_sequence_carrier,
    )
    from ..valueref import wrap_python_constant

    node = value.source_node or node
    if value.type_hint is void:
        logger.error('Inline argument must produce a value, but this expression returns void',
                     node=node, exc_type=TypeError)

    if value.is_python_value():
        literal = value.get_python_value()
        if is_pc_tuple_type(literal) or is_pc_list_type(literal):
            return wrap_python_constant(rebuild_sequence_carrier(literal, [
                _materialize_collected_argument(visitor, element, node)
                for element in get_sequence_elements(literal)
            ]))
        if is_pc_dict_type(literal):
            return wrap_python_constant(rebuild_mapping_carrier(literal, [
                (key, _materialize_collected_argument(visitor, element, node))
                for key, element in get_mapping_entries(literal)
            ]))
        return value

    from ..ir_helpers import initialize_storage

    value = visitor.value_dispatcher.prepare_assignment_rvalue(value, node)
    pc_type = value.get_pc_type()
    llvm_type = pc_type.get_llvm_type(visitor.module.context)
    slot = visitor._create_alloca_in_entry(llvm_type, 'inline_collected_arg')
    rvalue = visitor.read_rvalue(value)
    initialize_storage(
        visitor.builder, visitor._assignment_ir_value(rvalue, llvm_type), slot, pc_type)
    # The generated parameter move still transfers the original CFG owner.
    return value.clone(kind='address', value=slot, address=slot, storage=None)
