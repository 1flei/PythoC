"""
LLVM IR Builder - wraps llvmlite's ir.IRBuilder.

This is a simple code generation backend that produces LLVM IR.
It is a thin wrapper that delegates all operations to the underlying IRBuilder
without any ABI coercion.

For C-compatible calling conventions, use LLVMCBuilder instead.
"""

from math import gcd
from typing import Any, List, Optional
from llvmlite import ir

from .abstract import AbstractBuilder
from .. import llvm_extensions as floating


class _ConstantFunctionPointer(ir.FormattedConstant):
    @property
    def function_type(self):
        return self.type.pointee


class _AsmMemoryAttributes(ir.ArgumentAttributes):
    """Render an explicit storage type even when the operand is an opaque ptr."""

    def __init__(self, element_type):
        super().__init__(['elementtype'])
        self.element_type = element_type

    def _expand(self, name, typ):
        if name == 'elementtype':
            return f'elementtype({self.element_type})'
        return super()._expand(name, typ)



def _address_congruence(pointer, target):
    """Track the actual address and the contract of any storage projection."""
    if isinstance(pointer, (ir.AllocaInstr, ir.GlobalVariable)):
        alignment = pointer.align or target.primitive(pointer.type.pointee).alignment
        return (alignment, 0), (alignment, 0)
    if isinstance(pointer, ir.instructions.CastInstr) and pointer.opname == 'bitcast':
        return _address_congruence(pointer.operands[0], target)
    if not isinstance(pointer, (ir.GEPInstr, floating.ConstantAddress)):
        return (1, 0), None

    from ..target_layout import _llvm_context
    (modulus, displacement), projected = _address_congruence(pointer.pointer, target)
    current = pointer.source_etype
    step, offset = 0, 0
    for position, index in enumerate(pointer.indices):
        if position == 0 or isinstance(current, (ir.ArrayType, ir.VectorType)):
            if position:
                current = current.element
            stride = target.primitive(current).stride
            if isinstance(index, ir.Constant):
                offset += (index.constant or 0) * stride
            else:
                step = gcd(step, stride)
        else:
            if projected is None:
                projected = target.primitive(pointer.source_etype).alignment, 0
            member = index.constant
            offset += current.get_element_offset(
                target.target_data, member, _llvm_context(current),
            )
            current = current.elements[member]
    if projected is not None:
        projected = gcd(projected[0], step), projected[1] + offset
    return (gcd(modulus, step), displacement + offset), projected


def _memory_alignment(pointer):
    from ..target_layout import get_target_layout
    actual, _ = _address_congruence(pointer, get_target_layout())
    return gcd(*actual)


class LLVMBuilder(AbstractBuilder):
    """LLVM IR code generation backend.
    
    Wraps llvmlite's ir.IRBuilder to implement the AbstractBuilder interface.
    This is a thin wrapper that delegates all operations to the underlying IRBuilder.
    
    For C ABI-compatible code generation, use LLVMCBuilder instead.
    """
    
    def __init__(self, ir_builder: ir.IRBuilder = None):
        """Initialize with an optional ir.IRBuilder.
        
        Args:
            ir_builder: llvmlite IRBuilder instance. Can be set later.
        """
        self._builder = ir_builder
    
    @property
    def ir_builder(self) -> ir.IRBuilder:
        """Get the underlying ir.IRBuilder."""
        return self._builder
    
    @ir_builder.setter
    def ir_builder(self, builder: ir.IRBuilder):
        """Set the underlying ir.IRBuilder."""
        self._builder = builder
    
    # ========== Arithmetic Operations ==========
    
    def add(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.add(lhs, rhs, name=name)
    
    def sub(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.sub(lhs, rhs, name=name)
    
    def mul(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.mul(lhs, rhs, name=name)
    
    def sdiv(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.sdiv(lhs, rhs, name=name)
    
    def udiv(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.udiv(lhs, rhs, name=name)
    
    def srem(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.srem(lhs, rhs, name=name)
    
    def urem(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.urem(lhs, rhs, name=name)
    
    def fadd(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return floating.binary(self._builder, 'fadd', lhs, rhs, name=name)
    
    def fsub(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return floating.binary(self._builder, 'fsub', lhs, rhs, name=name)
    
    def fmul(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return floating.binary(self._builder, 'fmul', lhs, rhs, name=name)
    
    def fdiv(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return floating.binary(self._builder, 'fdiv', lhs, rhs, name=name)
    
    # ========== Bitwise Operations ==========
    
    def and_(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.and_(lhs, rhs, name=name)
    
    def or_(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.or_(lhs, rhs, name=name)
    
    def xor(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.xor(lhs, rhs, name=name)
    
    def shl(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.shl(lhs, rhs, name=name)
    
    def ashr(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.ashr(lhs, rhs, name=name)
    
    def lshr(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.lshr(lhs, rhs, name=name)

    # ========== Checked Arithmetic (LLVM intrinsics) ==========

    def sadd_with_overflow(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.sadd_with_overflow(lhs, rhs, name=name)

    def ssub_with_overflow(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.ssub_with_overflow(lhs, rhs, name=name)

    def smul_with_overflow(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.smul_with_overflow(lhs, rhs, name=name)

    def uadd_with_overflow(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.uadd_with_overflow(lhs, rhs, name=name)

    def usub_with_overflow(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.usub_with_overflow(lhs, rhs, name=name)

    def umul_with_overflow(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.umul_with_overflow(lhs, rhs, name=name)

    # ========== Comparison Operations ==========
    
    def icmp_signed(self, op: str, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.icmp_signed(op, lhs, rhs, name=name)
    
    def icmp_unsigned(self, op: str, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.icmp_unsigned(op, lhs, rhs, name=name)
    
    def fcmp_ordered(self, op: str, lhs: Any, rhs: Any, name: str = "") -> Any:
        return floating.compare(self._builder, op, lhs, rhs, ordered=True, name=name)
    
    def fcmp_unordered(self, op: str, lhs: Any, rhs: Any, name: str = "") -> Any:
        return floating.compare(self._builder, op, lhs, rhs, ordered=False, name=name)
    
    # ========== Memory Operations ==========
    
    def alloca(self, typ: Any, size: Any = None, name: str = "") -> Any:
        return self._builder.alloca(typ, size=size, name=name)

    def alloca_in_entry(self, typ, name):
        from ..ir_helpers import alloca_in_entry
        return alloca_in_entry(self, typ, name)
    
    def load(self, ptr: Any, name: str = "", align: Any = None) -> Any:
        if align is None:
            align = _memory_alignment(ptr)
        return self._builder.load(ptr, name=name, align=align)
    
    def store(self, value: Any, ptr: Any, align: Any = None) -> Any:
        if align is None:
            align = _memory_alignment(ptr)
        return self._builder.store(value, ptr, align=align)

    def store_nontemporal(self, value: Any, ptr: Any, align: int, volatile: bool = False):
        store = self.store_volatile if volatile else self.store
        instruction = store(value, ptr, align=align)
        hint = self._builder.module.add_metadata([ir.Constant(ir.IntType(32), 1)])
        instruction.set_metadata('nontemporal', hint)
        return instruction

    def aggregate_value(self, pc_type, values, node, context, *, emitter=None):
        from .composite_values import aggregate_value
        return aggregate_value(emitter or self, pc_type, values, node, context)

    def union_value(self, pc_type, member, name, node, context, constant_only, *, emitter=None):
        from .composite_values import union_value
        return union_value(emitter or self, pc_type, member, name, node, context, constant_only)

    def vector_value(self, pc_type, lanes, context, *, emitter=None):
        from .composite_values import vector_value
        return vector_value(emitter or self, pc_type, lanes, context)

    def load_atomic(
        self, ptr: Any, ordering: str, align: int, name: str = "",
        typ: Any = None,
    ) -> Any:
        return self._builder.load_atomic(
            ptr, ordering=ordering, align=align, name=name, typ=typ,
        )

    def require_atomic_alignment(self, ptr, alignment, name, node):
        from ..logger import logger
        from ..target_layout import get_target_layout
        target = get_target_layout()
        (modulus, displacement), projected = _address_congruence(ptr, target)
        available = gcd(modulus, displacement)
        if available >= alignment:
            return
        projection_alignment = gcd(*projected) if projected is not None else alignment
        if projection_alignment < alignment or displacement % gcd(modulus, alignment):
            logger.error(
                f'{name}: requires {alignment}-byte alignment, address provides '
                f'{max(available, projection_alignment) if projected else available}',
                node=node, exc_type=TypeError,
            )

        # Typed pointers may still refer to packed storage across a call.
        integer = ir.IntType(target.primitive(ptr.type).allocation_bits)
        address = self._builder.ptrtoint(ptr, integer)
        low_bits = self._builder.and_(address, ir.Constant(integer, alignment - 1))
        aligned = self._builder.icmp_unsigned('==', low_bits, ir.Constant(integer, 0))
        check_failed = self._builder.append_basic_block('atomic.misaligned')
        continuation = self._builder.append_basic_block('atomic.aligned')
        self._builder.cbranch(aligned, continuation, check_failed)
        self._builder.position_at_end(check_failed)
        self.trap()
        self._builder.position_at_end(continuation)

    def store_atomic(
        self, value: Any, ptr: Any, ordering: str, align: int,
    ) -> Any:
        return self._builder.store_atomic(
            value, ptr, ordering=ordering, align=align,
        )

    def atomic_rmw(
        self, op: str, ptr: Any, value: Any, ordering: str,
        name: str = "",
    ) -> Any:
        return self._builder.atomic_rmw(
            op, ptr, value, ordering=ordering, name=name,
        )

    def fence(self, ordering: str) -> Any:
        return self._builder.fence(ordering)

    def cmpxchg(
        self, ptr: Any, cmp: Any, value: Any, ordering: str,
        failordering: str = None, name: str = "",
    ) -> Any:
        return self._builder.cmpxchg(
            ptr, cmp, value, ordering=ordering,
            failordering=failordering, name=name,
        )
    
    def gep(self, ptr: Any, indices: List[Any], inbounds: bool = False, name: str = "") -> Any:
        constant = floating.fold_gep(ptr, indices, inbounds)
        if constant is not None:
            return constant
        return self._builder.gep(ptr, indices, inbounds=inbounds, name=name)
    
    # ========== Type Conversion ==========
    
    def trunc(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._builder.trunc(value, typ, name=name)
    
    def zext(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._builder.zext(value, typ, name=name)
    
    def sext(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._builder.sext(value, typ, name=name)
    
    def fptrunc(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._builder.fptrunc(value, typ, name=name)
    
    def fpext(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._builder.fpext(value, typ, name=name)
    
    def fptosi(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._builder.fptosi(value, typ, name=name)
    
    def fptoui(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._builder.fptoui(value, typ, name=name)
    
    def sitofp(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._builder.sitofp(value, typ, name=name)
    
    def uitofp(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._builder.uitofp(value, typ, name=name)
    
    def ptrtoint(self, value: Any, typ: Any, name: str = "") -> Any:
        constant = floating.fold_pointer_to_integer(value, typ)
        if constant is not None:
            return constant
        return self._builder.ptrtoint(value, typ, name=name)
    
    def inttoptr(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._builder.inttoptr(value, typ, name=name)
    
    def bitcast(self, value: Any, typ: Any, name: str = "") -> Any:
        constant = floating.fold_pointer_bitcast(value, typ)
        if constant is not None:
            return constant
        return self._builder.bitcast(value, typ, name=name)
    
    # ========== Control Flow ==========
    
    def branch(self, target: Any) -> Any:
        return self._builder.branch(target)
    
    def cbranch(self, cond: Any, truebr: Any, falsebr: Any) -> Any:
        return self._builder.cbranch(cond, truebr, falsebr)
    
    def switch(self, value: Any, default: Any) -> Any:
        return self._builder.switch(value, default)
    
    def ret(self, value: Any = None) -> Any:
        if value is None:
            return self._builder.ret_void()
        return self._builder.ret(value)
    
    def ret_void(self) -> Any:
        return self._builder.ret_void()
    
    def unreachable(self) -> Any:
        return self._builder.unreachable()

    def trap(self) -> Any:
        signature = ir.FunctionType(ir.VoidType(), [])
        intrinsic = self._builder.module.declare_intrinsic('llvm.trap', fnty=signature)
        self._builder.call(intrinsic, [])
        return self.unreachable()
    
    # ========== PHI and Select ==========
    
    def phi(self, typ: Any, name: str = "") -> Any:
        return self._builder.phi(typ, name=name)
    
    def select(self, cond: Any, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._builder.select(cond, lhs, rhs, name=name)
    
    # ========== Function Calls ==========
    
    def _call(self, fn, args, **options):
        # llvmlite's call instruction needs the signature on the operand.
        # Constant casts retain it on their pointer type.
        if (isinstance(fn, ir.Constant)
                and isinstance(getattr(fn.type, 'pointee', None), ir.FunctionType)):
            fn = _ConstantFunctionPointer(fn.type, fn.get_reference())
        return self._builder.call(fn, args, **options)

    def call(self, fn: Any, args: List[Any], name: str = "",
             return_type_hint: Any = None, arg_type_hints: List[Any] = None,
             cconv: Optional[str] = None) -> Any:
        """Call a function.
        
        Note: return_type_hint and arg_type_hints are ignored in this simple builder.
        Use LLVMCBuilder for ABI-aware calls.
        """
        return self._call(fn, args, name=name, cconv=cconv)
    
    def call_inline_asm(self, fn: Any, args: List[Any], name: str = "",
                        element_types: Any = None) -> Any:
        result = self._builder.call(fn, args, name=name)
        for index, element_type in (element_types or {}).items():
            result.arg_attributes[index] = _AsmMemoryAttributes(element_type)
        return result

    # ========== Aggregate Operations ==========
    
    def extract_value(self, agg: Any, idx: Any, name: str = "") -> Any:
        return self._builder.extract_value(agg, idx, name=name)
    
    def insert_value(self, agg: Any, value: Any, idx: Any, name: str = "") -> Any:
        return self._builder.insert_value(agg, value, idx, name=name)

    # ========== Vector Operations ==========

    def extract_element(self, vector: Any, idx: Any, name: str = "") -> Any:
        return self._builder.extract_element(vector, idx, name=name)

    def insert_element(self, vector: Any, value: Any, idx: Any, name: str = "") -> Any:
        return self._builder.insert_element(vector, value, idx, name=name)

    def shuffle_vector(self, vector1: Any, vector2: Any, mask: Any, name: str = "") -> Any:
        return self._builder.shuffle_vector(vector1, vector2, mask, name=name)
    
    # ========== Block Management ==========
    
    @property
    def block(self) -> Any:
        return self._builder.block
    
    def position_at_start(self, block: Any) -> None:
        self._builder.position_at_start(block)
    
    def position_at_end(self, block: Any) -> None:
        self._builder.position_at_end(block)
    
    def position_before(self, instr: Any) -> None:
        self._builder.position_before(instr)
    
    def position_after(self, instr: Any) -> None:
        self._builder.position_after(instr)
    
    # ========== Misc ==========
    
    def neg(self, value: Any, name: str = "") -> Any:
        return self._builder.neg(value, name=name)
    
    def fneg(self, value: Any, name: str = "") -> Any:
        return self._builder.fneg(value, name=name)
    
    def not_(self, value: Any, name: str = "") -> Any:
        return self._builder.not_(value, name=name)

    # ========== C ABI Varargs ==========

    def _get_va_lowering(self):
        """Lazily create the platform-specific va_arg lowering."""
        if not hasattr(self, '_va_lowering'):
            from .abi.varargs import get_va_arg_lowering
            triple = getattr(self._builder.module, 'triple', None)
            self._va_lowering = get_va_arg_lowering(triple)
        return self._va_lowering

    def va_start(self, name: str = "va_list") -> Any:
        return self._get_va_lowering().emit_va_start(self._builder)

    def va_arg(self, va_list_ptr: Any, pc_type: Any, name: str = "") -> Any:
        return self._get_va_lowering().emit_va_arg(
            self._builder, va_list_ptr, pc_type, name=name)

    def va_end(self, va_list_ptr: Any) -> None:
        self._get_va_lowering().emit_va_end(self._builder, va_list_ptr)
