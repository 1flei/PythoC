"""
Platform-specific va_arg lowering for C ABI varargs.

Clang does NOT rely on the LLVM generic va_arg instruction for most targets.
Instead, the frontend emits explicit GEP/load/store sequences that match
each target's va_list layout and register save area conventions.

We replicate the same approach here so that pythoc's bare *args functions
produce correct code on every platform the CI covers:

- Win64 (x86_64-windows-gnu):  va_list = i8*, slot = 8 bytes
- AArch64 Windows:             same as Win64
- x86_64 SysV (Linux/macOS):   va_list = { i32, i32, i8*, i8* }
- AArch64 AAPCS (Linux):       va_list = { i8*, i8*, i8*, i32, i32 }
- arm64-apple-darwin:          va_list = i8* stack cursor, args inline

Reference: clang/lib/CodeGen/Targets/{X86,AArch64}.cpp
"""

from abc import ABC, abstractmethod
from typing import Any

from llvmlite import ir


# ---- helpers shared by all lowerings ----

_i8 = ir.IntType(8)
_i32 = ir.IntType(32)
_i64 = ir.IntType(64)
_i8ptr = ir.PointerType(_i8)


def _get_or_declare(module, name, fn_ty):
    """Get an existing global or declare a new function."""
    try:
        return module.get_global(name)
    except KeyError:
        return ir.Function(module, fn_ty, name)


def _call_va_start(builder, ap_ptr):
    fn = _get_or_declare(
        builder.module, "llvm.va_start",
        ir.FunctionType(ir.VoidType(), [_i8ptr]),
    )
    builder.call(fn, [ap_ptr])


def _call_va_end(builder, ap_ptr):
    fn = _get_or_declare(
        builder.module, "llvm.va_end",
        ir.FunctionType(ir.VoidType(), [_i8ptr]),
    )
    builder.call(fn, [ap_ptr])


def _aarch64_argument_layout(builder, pc_type):
    from . import get_target_abi

    abi = get_target_abi(builder.module.triple)
    argument = abi.classify_argument_type(pc_type, builder.module.context)
    target = argument.original_type
    size = 8 if argument.is_indirect else abi.get_type_size(target)
    alignment = 8 if argument.is_indirect else abi.get_type_alignment(target)
    return argument, size, alignment


def _align_address(builder, pointer, alignment):
    if alignment <= 8:
        return pointer
    address = builder.ptrtoint(pointer, _i64)
    aligned = builder.and_(builder.add(address, ir.Constant(_i64, alignment - 1)),
                           ir.Constant(_i64, -alignment))
    return builder.inttoptr(aligned, _i8ptr)


def _load_aarch64_argument(builder, address, argument, name):
    target = argument.original_type
    if argument.is_indirect:
        slot = builder.bitcast(address, target.as_pointer().as_pointer())
        return builder.load(builder.load(slot), name=name)
    return builder.load(builder.bitcast(address, target.as_pointer()), name=name)


# ---- abstract base ----

class VAArgLowering(ABC):
    """Abstract base for platform-specific va_arg code emission."""

    @abstractmethod
    def emit_va_start(self, builder) -> Any:
        """Emit va_start. Returns an i8* pointer to the va_list storage."""

    @abstractmethod
    def emit_va_arg(self, builder, va_list_ptr, pc_type, name="") -> Any:
        """Emit va_arg. Returns the loaded value of *pc_type*."""

    def emit_va_end(self, builder, va_list_ptr) -> None:
        """Emit va_end. Default implementation calls llvm.va_end."""
        _call_va_end(builder, va_list_ptr)


# =========================================================================
# Win64 / AArch64-Windows
# =========================================================================

class VoidPtrVAArgLowering(VAArgLowering):
    """Win64 and AArch64-Windows va_arg lowering.

    va_list is a simple ``i8*``.  Each slot is 8-byte aligned.
    Types > 8 bytes (or not power-of-2 sized) are passed indirectly
    (the slot holds a pointer to the actual value).

    Replicates clang's ``emitVoidPtrDirectVAArg`` / ``WinX86_64ABIInfo::EmitVAArg``.
    """

    SLOT_SIZE = 8  # every slot is 8-byte aligned on Win64

    def emit_va_start(self, builder) -> Any:
        # Win64 va_list is just an i8** (pointer to the current arg pointer).
        alloca = builder.alloca(_i8ptr, name="va_list")
        ap = builder.bitcast(alloca, _i8ptr)
        _call_va_start(builder, ap)
        return ap

    def emit_va_arg(self, builder, va_list_ptr, pc_type, name="") -> Any:
        from ...target_layout import get_target_layout

        target_type = pc_type.get_llvm_type(builder.module.context)
        type_sz = get_target_layout(builder.module.triple).primitive(target_type).allocation_size
        if not type_sz:
            return ir.Constant(target_type, None)

        # Load current arg pointer
        ap_addr = builder.bitcast(va_list_ptr, ir.PointerType(_i8ptr))
        cur_ptr = builder.load(ap_addr, name="argp.cur")

        # Both a direct value and an indirect argument pointer occupy one slot.
        next_ptr = builder.gep(cur_ptr, [ir.Constant(_i32, self.SLOT_SIZE)],
                               name="argp.next")
        builder.store(next_ptr, ap_addr)

        # Types that don't fit in 8 bytes or aren't 1/2/4/8 are indirect:
        # the slot holds a pointer to the real value.
        is_indirect = type_sz > 8 or type_sz not in (1, 2, 4, 8)

        if is_indirect:
            ptr_to_val = builder.bitcast(
                cur_ptr, ir.PointerType(ir.PointerType(target_type)))
            actual_ptr = builder.load(ptr_to_val, name="indirect.ptr")
            return builder.load(actual_ptr, name=name or "va.arg")

        typed_ptr = builder.bitcast(cur_ptr, ir.PointerType(target_type))
        return builder.load(typed_ptr, name=name or "va.arg")

    # va_end is the default (calls llvm.va_end)


# =========================================================================
# x86_64 System V (Linux / macOS)
# =========================================================================

class X86_64SysVVAArgLowering(VAArgLowering):
    """x86_64 System V ABI va_arg lowering.

    va_list = [1 x { i32, i32, i8*, i8* }]
      field 0: gp_offset   (i32)
      field 1: fp_offset   (i32)
      field 2: overflow_arg_area (i8*)
      field 3: reg_save_area    (i8*)

    GP args live at reg_save_area + gp_offset  (6 regs, 0..47)
    FP args live at reg_save_area + fp_offset  (8 regs, 48..175)
    Stack arguments live at overflow_arg_area. On x87 the stack
    argument occupies a sixteen-byte slot with sixteen-byte alignment.

    Register and memory carriers use the same classification as ordinary calls.
    """

    # va_list struct layout
    _va_list_tag = ir.LiteralStructType([_i32, _i32, _i8ptr, _i8ptr])
    _va_list_type = ir.ArrayType(_va_list_tag, 1)

    # Offsets into register save area
    GP_MAX_OFFSET = 48   # 6 GP regs * 8 bytes
    FP_MAX_OFFSET = 176  # GP_MAX_OFFSET + 8 XMM regs * 16 bytes

    def emit_va_start(self, builder) -> Any:
        alloca = builder.alloca(self._va_list_type, name="va_list")
        ap = builder.bitcast(alloca, _i8ptr)
        _call_va_start(builder, ap)
        return ap

    def emit_va_arg(self, builder, va_list_ptr, pc_type, name="") -> Any:
        from . import get_target_abi
        from .coercion import unpack_coerced_parameter

        abi = get_target_abi(builder.module.triple)
        arg = abi.classify_argument_type(pc_type, builder.module.context)
        target = arg.original_type
        size = abi.get_type_size(target)
        if not size:
            return ir.Constant(target, None)

        cursor = builder.bitcast(va_list_ptr, self._va_list_tag.as_pointer())
        size = (size + 7) & -8
        alignment = max(8, abi.get_type_alignment(target))
        if arg.is_indirect:
            return self._emit_stack_va_arg(builder, cursor, target, name,
                                           size=size, alignment=alignment)

        carrier = arg.abi_type
        split_carrier = abi.is_struct_type(carrier)
        parts = carrier.elements if split_carrier else (carrier,)
        registers = tuple(abi._required_registers(part) for part in parts)
        strides = (8, 16)
        gp_slots, sse_slots = map(sum, zip(*registers))
        sizes = (gp_slots * strides[0], sse_slots * strides[1])
        if not any(sizes):
            return self._emit_stack_va_arg(builder, cursor, target, name,
                                           size=size, alignment=alignment)

        # Inspect both banks before consuming either. A mixed argument goes
        # entirely on the stack if one bank cannot supply its part.
        limits = (self.GP_MAX_OFFSET, self.FP_MAX_OFFSET)
        zero = ir.Constant(_i32, 0)
        offsets = {}
        fits = ir.Constant(ir.IntType(1), 1)
        for bank, (used, limit) in enumerate(zip(sizes, limits)):
            if used:
                slot = builder.gep(cursor, [zero, ir.Constant(_i32, bank)])
                offset = builder.load(slot)
                offsets[bank] = (slot, offset)
                fits = builder.and_(fits, builder.icmp_unsigned(
                    '<=', offset, ir.Constant(_i32, limit - used)))

        function = builder.function
        in_regs = function.append_basic_block('vaarg.registers')
        on_stack = function.append_basic_block('vaarg.stack')
        done = function.append_basic_block('vaarg.end')
        builder.cbranch(fits, in_regs, on_stack)

        builder.position_at_end(in_regs)
        saved = builder.load(builder.gep(cursor, [zero, ir.Constant(_i32, 3)]))
        consumed = [0, 0]
        values = []
        for part, (gp, sse) in zip(parts, registers):
            bank = int(sse != 0)
            offset = builder.add(offsets[bank][1], ir.Constant(_i32, consumed[bank]))
            address = builder.gep(saved, [offset])
            values.append(builder.load(builder.bitcast(address, part.as_pointer()), align=1))
            consumed[bank] += (gp + sse) * strides[bank]
        for bank, (slot, offset) in offsets.items():
            builder.store(builder.add(offset, ir.Constant(_i32, sizes[bank])), slot)

        value = values[0]
        if split_carrier:
            value = ir.Constant(carrier, ir.Undefined)
            for index, part in enumerate(values):
                value = builder.insert_value(value, part, index)
        if arg.needs_coercion:
            value = unpack_coerced_parameter(builder, value, target, carrier, is_byval=False)
        builder.branch(done)

        builder.position_at_end(on_stack)
        stacked = self._emit_stack_va_arg(builder, cursor, target, name,
                                          size=size, alignment=alignment)
        builder.branch(done)

        builder.position_at_end(done)
        result = builder.phi(target, name=name or 'va.arg')
        result.add_incoming(value, in_regs)
        result.add_incoming(stacked, on_stack)
        return result

    def _emit_stack_va_arg(self, builder, va_struct_ptr, target_type, name,
                           *, alignment, size):
        overflow_p = builder.gep(
            va_struct_ptr, [ir.Constant(_i32, 0), ir.Constant(_i32, 2)],
            name="overflow_p")
        overflow = builder.load(overflow_p, name="overflow")
        if alignment > 8:
            address = builder.ptrtoint(overflow, _i64)
            rounded = builder.add(address, ir.Constant(_i64, alignment - 1))
            aligned = builder.and_(rounded, ir.Constant(_i64, -alignment))
            overflow = builder.inttoptr(aligned, _i8ptr, name="overflow.aligned")
        value = builder.load(
            builder.bitcast(overflow, ir.PointerType(target_type)),
            name=name or "va.arg", align=alignment)
        next_address = builder.gep(overflow, [ir.Constant(_i32, size)],
                                   name="new_overflow")
        builder.store(next_address, overflow_p)
        return value

# =========================================================================
# AArch64 AAPCS (Linux)
# =========================================================================

class AArch64AAPCSVAArgLowering(VAArgLowering):
    """AArch64 AAPCS (Linux/generic) va_arg lowering.

    va_list = { i8* __stack, i8* __gr_top, i8* __vr_top,
                i32 __gr_offs, i32 __vr_offs }

    GP regs saved below __gr_top; __gr_offs starts negative and grows to 0.
    FP/SIMD regs saved below __vr_top; __vr_offs starts negative and grows to 0.
    Stack args live at __stack (bump forward by align(size, 8)).

    Uses the target ABI's argument classification for register and stack slots.
    """

    _va_list_type = ir.LiteralStructType([_i8ptr, _i8ptr, _i8ptr, _i32, _i32])

    def emit_va_start(self, builder) -> Any:
        alloca = builder.alloca(self._va_list_type, name="va_list")
        ap = builder.bitcast(alloca, _i8ptr)
        _call_va_start(builder, ap)
        return ap

    def emit_va_arg(self, builder, va_list_ptr, pc_type, name="") -> Any:
        from ...target_layout import align_up
        from .coercion import unpack_coerced_parameter

        argument, size, alignment = _aarch64_argument_layout(builder, pc_type)
        target_type = argument.original_type
        if not size:
            return ir.Constant(target_type, None)
        va_struct_ptr = builder.bitcast(
            va_list_ptr, ir.PointerType(self._va_list_type))

        carrier = argument.abi_type
        register_type = carrier.element if isinstance(carrier, ir.ArrayType) else carrier
        is_fp = isinstance(register_type, (ir.HalfType, ir.FloatType, ir.DoubleType, ir.VectorType))
        register_count = carrier.count if isinstance(carrier, ir.ArrayType) else 1
        reg_size = 16 * register_count if is_fp else align_up(size, 8)

        # Offsets:
        #   __stack=0, __gr_top=1, __vr_top=2, __gr_offs=3, __vr_offs=4
        offs_idx = ir.Constant(_i32, 4 if is_fp else 3)
        top_idx = ir.Constant(_i32, 2 if is_fp else 1)

        fn = builder.function

        # Load current offset
        offs_p = builder.gep(
            va_struct_ptr, [ir.Constant(_i32, 0), offs_idx],
            name="offs_p")
        offs = builder.load(offs_p, name="reg_offs")

        # If offset >= 0, already on stack
        on_stack_check = builder.icmp_signed(
            ">=", offs, ir.Constant(_i32, 0), name="using_stack")

        maybe_reg_bb = fn.append_basic_block("vaarg.maybe_reg")
        on_stack_bb = fn.append_basic_block("vaarg.on_stack")
        in_reg_bb = fn.append_basic_block("vaarg.in_reg")
        end_bb = fn.append_basic_block("vaarg.end")

        builder.cbranch(on_stack_check, on_stack_bb, maybe_reg_bb)

        # ---- maybe_reg: try to allocate from register save area ----
        builder.position_at_end(maybe_reg_bb)
        if not is_fp and alignment > 8:
            offs = builder.and_(builder.add(offs, ir.Constant(_i32, alignment - 1)),
                                ir.Constant(_i32, -alignment))
        new_offs = builder.add(offs, ir.Constant(_i32, reg_size),
                               name="new_offs")
        builder.store(new_offs, offs_p)

        in_regs = builder.icmp_signed(
            "<=", new_offs, ir.Constant(_i32, 0), name="inreg")
        builder.cbranch(in_regs, in_reg_bb, on_stack_bb)

        # ---- in_reg: fetch from register save area ----
        builder.position_at_end(in_reg_bb)
        top = builder.load(
            builder.gep(va_struct_ptr,
                        [ir.Constant(_i32, 0), top_idx]),
            name="reg_top")
        # reg_top points PAST the save area; offset is negative
        reg_addr = builder.gep(top, [offs], name="reg_addr")
        if is_fp and register_count > 1:
            packed = ir.Constant(carrier, ir.Undefined)
            for index in range(register_count):
                slot = builder.gep(reg_addr, [ir.Constant(_i32, 16 * index)])
                part = builder.load(builder.bitcast(slot, register_type.as_pointer()))
                packed = builder.insert_value(packed, part, index)
            reg_val = unpack_coerced_parameter(builder, packed, target_type, carrier, False)
        else:
            reg_val = _load_aarch64_argument(builder, reg_addr, argument, "reg_val")
        builder.branch(end_bb)
        in_reg_final = builder.block

        # ---- on_stack: fetch from __stack ----
        builder.position_at_end(on_stack_bb)
        stack_p = builder.gep(
            va_struct_ptr, [ir.Constant(_i32, 0), ir.Constant(_i32, 0)],
            name="stack_p")
        stack_ptr = _align_address(builder, builder.load(stack_p, name="stack"), alignment)
        stack_val = _load_aarch64_argument(builder, stack_ptr, argument, "stack_val")

        # Advance __stack by align(type_size, 8)
        stack_advance = align_up(size, 8)
        new_stack = builder.gep(
            stack_ptr, [ir.Constant(_i32, stack_advance)],
            name="new_stack")
        builder.store(new_stack, stack_p)
        builder.branch(end_bb)
        on_stack_final = builder.block

        # ---- merge ----
        builder.position_at_end(end_bb)
        phi = builder.phi(target_type, name=name or "va.arg")
        phi.add_incoming(reg_val, in_reg_final)
        phi.add_incoming(stack_val, on_stack_final)
        return phi


# =========================================================================
# Factory
# =========================================================================
# Apple Silicon Darwin (arm64-apple-darwin)
# =========================================================================

class AArch64DarwinVAArgLowering(VAArgLowering):
    """Apple Silicon Darwin va_arg lowering.

    va_list is a plain ``i8*`` stack cursor with 8-byte slots.
    Indirect arguments occupy one pointer slot.
    """

    def emit_va_start(self, builder) -> Any:
        alloca = builder.alloca(_i8ptr, name="va_list")
        ap = builder.bitcast(alloca, _i8ptr)
        _call_va_start(builder, ap)
        return ap

    def emit_va_arg(self, builder, va_list_ptr, pc_type, name="") -> Any:
        from ...target_layout import align_up

        argument, size, alignment = _aarch64_argument_layout(builder, pc_type)
        if not size:
            return ir.Constant(argument.original_type, None)
        ap_addr = builder.bitcast(va_list_ptr, ir.PointerType(_i8ptr))
        cur_ptr = _align_address(builder, builder.load(ap_addr, name="argp.cur"), alignment)

        advance = align_up(size, 8)
        next_ptr = builder.gep(
            cur_ptr, [ir.Constant(_i32, advance)], name="argp.next")
        builder.store(next_ptr, ap_addr)

        return _load_aarch64_argument(builder, cur_ptr, argument, name or "va.arg")


# =========================================================================

class AArch32VAArgLowering(VAArgLowering):
    def __init__(self, triple):
        self.triple = triple

    def emit_va_start(self, builder):
        slot = builder.alloca(_i8ptr, name='va_list')
        address = builder.bitcast(slot, _i8ptr)
        _call_va_start(builder, address)
        return address

    def emit_va_arg(self, builder, va_list_ptr, pc_type, name=''):
        target_type = pc_type.get_llvm_type(builder.module.context)
        from ...target_layout import align_up, get_target_layout

        layout = get_target_layout(self.triple).primitive(target_type)
        alignment = min(8, max(4, layout.alignment))
        address = builder.bitcast(va_list_ptr, ir.PointerType(_i8ptr))
        current = builder.load(address, name='argp.cur')
        if alignment > 4:
            pointer = builder.ptrtoint(current, _i32)
            pointer = builder.add(pointer, ir.Constant(_i32, alignment - 1))
            pointer = builder.and_(pointer, ir.Constant(_i32, -alignment))
            current = builder.inttoptr(pointer, _i8ptr)
        advance = align_up(layout.allocation_size, 4)
        next_pointer = builder.gep(current, [ir.Constant(_i32, advance)], name='argp.next')
        builder.store(next_pointer, address)
        typed = builder.bitcast(current, ir.PointerType(target_type))
        return builder.load(typed, align=alignment, name=name or 'va.arg')


def get_va_arg_lowering(triple: str | None = None) -> VAArgLowering:
    """Get the appropriate va_arg lowering for the given target triple.

    Args:
        triple: Target triple string. If None, uses the configured object target.

    Returns:
        A VAArgLowering instance.
    """
    from . import _abi_target_triple, _uses_aapcs32, get_target_abi

    triple = _abi_target_triple(triple)
    get_target_abi(triple)
    triple_lower = triple.lower()
    arch = triple_lower.split('-')[0]
    is_windows = (
        'windows' in triple_lower
        or 'win32' in triple_lower
        or 'mingw' in triple_lower
    )

    if is_windows:
        # Both x86_64-windows and aarch64-windows use the simple
        # void-pointer va_list model (MS ABI).
        return VoidPtrVAArgLowering()

    if arch in ('aarch64', 'arm64'):
        if 'apple' in triple_lower or 'darwin' in triple_lower:
            return AArch64DarwinVAArgLowering()
        return AArch64AAPCSVAArgLowering()

    if _uses_aapcs32(triple):
        return AArch32VAArgLowering(triple)

    # x86_64 SysV (Linux, macOS, FreeBSD, ...)
    return X86_64SysVVAArgLowering()
