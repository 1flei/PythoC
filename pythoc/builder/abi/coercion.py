"""
ABI coercion helpers for struct values.

This module provides functions to:
1. Pack a struct value into a coerced type (for returns)
2. Unpack a coerced value back to a struct (at call sites)
3. Unpack coerced parameters back to struct (at function entry)
"""

from dataclasses import dataclass
from typing import Optional
from llvmlite import ir

from ...ir_helpers import alloca_in_entry

from .base import CoercedType, PassingKind


@dataclass(frozen=True)
class _AggregateStorage:
    """An aggregate value already materialized in private storage."""

    address: ir.Value

    @property
    def type(self):
        return self.address.type.pointee


def pack_struct_for_return(builder: ir.IRBuilder, struct_value: ir.Value,
                          coercion: CoercedType) -> ir.Value:
    """Pack a struct value into the coerced return type.
    
    For example, {i32, i32} -> i64
    
    Args:
        builder: LLVM IR builder
        struct_value: The struct value to pack
        coercion: ABI coercion info
        
    Returns:
        The packed value in the coerced type
    """
    if not coercion.needs_coercion:
        return struct_value
    
    if coercion.is_indirect:
        # sret: caller provides pointer, we store to it
        # This is handled differently - the function signature changes
        raise ValueError("Indirect (sret) returns should be handled at function level")
    
    original_type = coercion.original_type
    coerced_type = coercion.coerced_type
    
    return _coerce_storage(builder, struct_value, original_type, coerced_type)


def _coerce_storage(builder, value, source, target):
    from ...target_layout import get_target_layout
    layout = get_target_layout()
    # A register carrier can widen a partial eightbyte, or omit tail padding.
    source_size = layout.primitive(source).allocation_size
    target_size = layout.primitive(target).allocation_size
    wider = target_size > source_size
    slot = alloca_in_entry(builder, target if wider else source, name="abi.slot")
    if wider:
        builder.store(ir.Constant(target, None), slot)
    src = builder.bitcast(slot, ir.PointerType(source))
    dst = builder.bitcast(slot, ir.PointerType(target))
    builder.store(value, src, align=1)
    return builder.load(dst, align=1, name="abi.value")


def _copy_aggregate_storage(builder, destination, source, *, volatile=False):
    """Copy between distinct aggregate slots without materializing an SSA aggregate."""
    from ...target_layout import get_target_layout

    if destination.type.pointee != source.type.pointee:
        raise TypeError(f"Cannot copy aggregate from {source.type} to {destination.type}")
    module = builder.module
    size = get_target_layout(module.triple).primitive(source.type.pointee).allocation_size
    byte_ptr = ir.IntType(8).as_pointer()
    length = ir.Constant(ir.IntType(64), size)
    intrinsic = module.declare_intrinsic('llvm.memcpy', [byte_ptr, byte_ptr, length.type])
    builder.call(intrinsic, [
        builder.bitcast(destination, byte_ptr),
        builder.bitcast(source, byte_ptr),
        length,
        ir.Constant(ir.IntType(1), int(volatile)),
    ])


def _snapshot_aggregate_storage(builder, source):
    slot = alloca_in_entry(builder, source.type.pointee, name='aggregate.value')
    _copy_aggregate_storage(builder, slot, source)
    return _AggregateStorage(slot)


def unpack_struct_from_return(builder: ir.IRBuilder, coerced_value: ir.Value,
                             coercion: CoercedType) -> ir.Value:
    """Unpack a coerced return value back to a struct.
    
    For example, i64 -> {i32, i32}
    
    Args:
        builder: LLVM IR builder
        coerced_value: The coerced value from function call
        coercion: ABI coercion info
        
    Returns:
        The unpacked struct value
    """
    if not coercion.needs_coercion:
        return coerced_value
    
    if coercion.is_indirect:
        # sret: we already have the struct in memory
        raise ValueError("Indirect (sret) returns should be handled at call site")
    
    original_type = coercion.original_type
    coerced_type = coercion.coerced_type
    
    return _coerce_storage(builder, coerced_value, coerced_type, original_type)


def create_sret_alloca(builder: ir.IRBuilder, struct_type: ir.Type) -> ir.AllocaInstr:
    """Create an alloca for sret (indirect return).
    
    Args:
        builder: LLVM IR builder (should be positioned at function entry)
        struct_type: The struct type being returned
        
    Returns:
        Alloca instruction for the sret buffer
    """
    return alloca_in_entry(builder, struct_type, name="sret.buf")


def pack_struct_for_argument(builder: ir.IRBuilder, struct_value: ir.Value,
                            coercion: CoercedType) -> ir.Value:
    """Pack a struct value into the coerced argument type.
    
    For example, {i32, i32} -> i64 when passing as argument
    
    Args:
        builder: LLVM IR builder
        struct_value: The struct value to pack (may be value or pointer)
        coercion: ABI coercion info
        
    Returns:
        The packed value in the coerced type
    """
    if isinstance(struct_value, _AggregateStorage):
        if coercion.is_indirect:
            return _snapshot_aggregate_storage(builder, struct_value.address).address
        struct_value = builder.load(struct_value.address, name='arg.load')

    if not coercion.needs_coercion:
        return struct_value
    
    original_type = coercion.original_type
    
    # If struct_value is a pointer to the aggregate, load it first
    # This handles the case where we have an address-kind ValueRef
    if isinstance(struct_value.type, ir.PointerType):
        pointee = struct_value.type.pointee
        if pointee == original_type:
            # It's a pointer to the aggregate, load it
            struct_value = builder.load(struct_value, name="arg.load")
        elif isinstance(pointee, ir.PointerType):
            # Double pointer - load once to get the pointer, then load again
            struct_value = builder.load(struct_value, name="arg.load.ptr")
            if struct_value.type == ir.PointerType(original_type):
                struct_value = builder.load(struct_value, name="arg.load.val")
    
    if coercion.is_indirect:
        # byval: pass pointer to copy
        # Allocate and store, return pointer
        alloca = alloca_in_entry(builder, original_type, name="arg.byval")
        builder.store(struct_value, alloca)
        return alloca
    
    coerced_type = coercion.coerced_type
    
    return _coerce_storage(builder, struct_value, original_type, coerced_type)


def unpack_coerced_parameter(builder, coerced_value: ir.Value,
                            original_type: ir.Type, coerced_type: ir.Type,
                            is_byval: bool) -> ir.Value:
    """Unpack a coerced parameter back to its original struct type.

    This is used at function entry to convert ABI-coerced parameters
    back to their original struct types.

    For example:
    - i64 -> {i32, i32} (small struct coercion)
    - ptr -> load from ptr (byval)

    Args:
        builder: Builder for generating instructions (ir.IRBuilder or
                 ControlFlowBuilder - any object with load/alloca/store/bitcast)
        coerced_value: The coerced parameter value
        original_type: The original struct type
        coerced_type: The coerced type (i64, {i64, i64}, or ptr)
        is_byval: Whether this is a byval parameter (pointer to copy)

    Returns:
        The unpacked struct value
    """
    if is_byval:
        # byval: coerced_value is a pointer to the struct, just load it
        return builder.load(coerced_value, name="param.byval.load")
    
    return _coerce_storage(builder, coerced_value, coerced_type, original_type)
