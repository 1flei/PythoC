"""Evaluate pure builder operations on LLVM constants."""

from dataclasses import dataclass
from functools import partial
import math
import operator
from typing import Callable

from llvmlite import ir

from .. import llvm_extensions as floating
from ..ir_helpers import is_link_time_constant
from .llvm_result_types import infer_result_type


_COMPARISONS = {
    '==': operator.eq, '!=': operator.ne,
    '<': operator.lt, '<=': operator.le,
    '>': operator.gt, '>=': operator.ge,
}


def _bits(value, width):
    return value & ((1 << width) - 1)


def _signed(value, width):
    sign = 1 << (width - 1)
    return (value ^ sign) - sign


def _integer_binary(function, left, right):
    a = floating.integer_immediate(left)
    b = floating.integer_immediate(right)
    if a is None or b is None or left.type != right.type:
        return None
    width = left.type.width
    result = function(_bits(a, width), _bits(b, width), width)
    if result is not None:
        return ir.Constant(left.type, _bits(result, width))
    return None


def _divide(a, b, width, *, signed, remainder):
    if signed:
        a, b = _signed(a, width), _signed(b, width)
    if b == 0 or (signed and a == -(1 << (width - 1)) and b == -1):
        return None
    quotient = abs(a) // abs(b)
    if (a < 0) != (b < 0):
        quotient = -quotient
    return a - quotient * b if remainder else quotient


def _shift(a, b, width, *, direction):
    if b >= width:
        return None
    if direction == 'left':
        return a << b
    if direction == 'arithmetic':
        a = _signed(a, width)
    return a >> b


def _integer_unary(function, value):
    immediate = floating.integer_immediate(value)
    if immediate is None:
        return None
    return ir.Constant(value.type, _bits(function(immediate), value.type.width))


def _integer_cast(value, target, *, signed=False):
    immediate = floating.integer_immediate(value)
    if immediate is None:
        return None
    bits = _bits(immediate, value.type.width)
    if signed:
        bits = _signed(bits, value.type.width)
    return ir.Constant(target, _bits(bits, target.width))


def _integer_compare(predicate, left, right, *, signed):
    a = floating.integer_immediate(left)
    b = floating.integer_immediate(right)
    if left.type != right.type:
        return None
    if a is not None and b is not None:
        width = left.type.width
        a, b = _bits(a, width), _bits(b, width)
        if signed:
            a, b = _signed(a, width), _signed(b, width)
    elif isinstance(left.type, ir.PointerType):
        known_address = constant_key(left)
        if known_address is None or known_address != constant_key(right):
            return None
        a = b = 0  # Identical relocations compare equal before linking.
    else:
        return None
    return ir.Constant(ir.IntType(1), int(_COMPARISONS[predicate](a, b)))


def _overflow(function, left, right, *, signed):
    a = floating.integer_immediate(left)
    b = floating.integer_immediate(right)
    if a is None or b is None or left.type != right.type:
        return None
    typ = left.type
    a, b = _bits(a, typ.width), _bits(b, typ.width)
    if signed:
        a, b = _signed(a, typ.width), _signed(b, typ.width)
    result = function(a, b)
    bits = _bits(result, typ.width)
    represented = _signed(bits, typ.width) if signed else bits
    flag = ir.IntType(1)
    return ir.Constant(ir.LiteralStructType([typ, flag]), (bits, int(represented != result)))


def _float_binary(operation, left, right):
    if (left.type == right.type and floating.float_immediate(left) is not None
            and floating.float_immediate(right) is not None):
        return floating.binary(None, operation, left, right)
    return None


def _float_compare(predicate, left, right, *, ordered):
    if (left.type == right.type and floating.float_immediate(left) is not None
            and floating.float_immediate(right) is not None):
        return floating.compare(None, predicate, left, right, ordered=ordered)
    return None


def _float_negate(value):
    immediate = floating.float_immediate(value)
    return None if immediate is None else floating.constant(value.type, -immediate)


def _float_cast(value, target, *, source_unsigned=False, target_unsigned=False):
    if floating.is_float_type(target):
        known = (floating.float_immediate(value) is not None
                 or floating.integer_immediate(value) is not None)
    else:
        known = isinstance(target, ir.IntType) and floating.float_immediate(value) is not None
    if known:
        return floating.convert(None, value, target, source_unsigned=source_unsigned,
                                target_unsigned=target_unsigned)
    return None


def _elements(value):
    if not isinstance(value, ir.Constant):
        return None
    elements = value.type.elements
    if value.constant is None or value.constant is ir.Undefined:
        return [ir.Constant(typ, value.constant) for typ in elements]
    if isinstance(value.constant, bytearray):
        return [ir.Constant(typ, byte) for typ, byte in zip(elements, value.constant)]
    return value.constant


def storage_projection(storage_type, path, indices):
    """Resolve a constant GEP within one allocation, including array decay."""
    offsets = []
    for index in indices:
        bits = floating.integer_immediate(index)
        if bits is None:
            return None
        width = index.type.width
        offsets.append(_signed(_bits(bits, width), width))

    if not offsets:
        return path
    first, *fields = offsets
    typ = storage_type
    for index in path[:-1]:
        typ = typ.elements[index]
    if path:
        index = path[-1]
        if first != 0:
            if not isinstance(typ, ir.ArrayType) or not 0 <= index + first < typ.count:
                return None
            index += first
            path = (*path[:-1], index)
        typ = typ.elements[index]
    elif first != 0:
        return None

    for index in fields:
        if (not isinstance(typ, (ir.ArrayType, ir.BaseStructType))
                or not 0 <= index < len(typ.elements)):
            return None
        typ = typ.elements[index]
    return (*path, *fields)


def _extract(value, path):
    for index in path:
        if not isinstance(value, ir.Constant) or not 0 <= index < len(value.type.elements):
            return None
        if value.constant is None or value.constant is ir.Undefined:
            value = ir.Constant(value.type.elements[index], value.constant)
        elif isinstance(value.constant, bytearray):
            value = ir.Constant(value.type.element, value.constant[index])
        else:
            value = value.constant[index]
    return value


def _insert(value, item, path):
    if not path:
        return item if is_link_time_constant(item) else None
    index, *rest = path
    elements = _elements(value)
    if elements is None or not 0 <= index < len(elements):
        return None
    replacement = _insert(elements[index], item, rest)
    if replacement is None:
        return None
    result = list(elements)
    result[index] = replacement
    return ir.Constant(value.type, result)


def _extract_value(value, path):
    return _extract(value, (path,) if isinstance(path, int) else path)


def _insert_value(value, item, path):
    return _insert(value, item, (path,) if isinstance(path, int) else path)


def _extract_element(value, index):
    idx = floating.integer_immediate(index)
    return None if idx is None else _extract(value, (idx,))


def _insert_element(value, item, index):
    idx = floating.integer_immediate(index)
    return None if idx is None else _insert(value, item, (idx,))


def _shuffle(left, right, mask):
    lhs, rhs, indices = _elements(left), _elements(right), _elements(mask)
    if lhs is None or rhs is None or indices is None:
        return None
    lanes = [*lhs, *rhs]
    selected = []
    for index in indices:
        lane = floating.integer_immediate(index)
        if index.constant is ir.Undefined or lane == -1:
            selected.append(ir.Constant(left.type.element, ir.Undefined))
        elif lane is not None and 0 <= lane < len(lanes):
            selected.append(lanes[lane])
        else:
            return None
    return ir.Constant(ir.VectorType(left.type.element, len(selected)), selected)


def _select(condition, left, right):
    known = constant_condition(condition)
    return None if known is None else (left if known else right)


def _bitcast(value, target):
    if value.type == target:
        return value
    if not isinstance(value, ir.Constant):
        return floating.fold_pointer_bitcast(value, target)
    source_format = floating.format_for_type(value.type)
    target_format = floating.format_for_type(target)
    if target_format is not None and value.type == ir.IntType(target_format.bits):
        bits = floating.integer_immediate(value)
        if bits is not None:
            exact = floating.FloatValue(target_format, _bits(bits, target_format.bits))
            materialized = floating.constant(target, exact)
            if target_format.encode(materialized.constant).bits == exact.bits:
                return materialized
            return None
    if source_format is not None and target == ir.IntType(source_format.bits):
        number = floating.float_immediate(value)
        if number is not None:
            return ir.Constant(target, source_format.encode(number).bits)
    return floating.fold_pointer_bitcast(value, target)


def _int_to_pointer(value, target):
    bits = floating.integer_immediate(value)
    if bits is None:
        return None
    if _bits(bits, value.type.width) == 0:
        return ir.Constant(target, None)
    return value.inttoptr(target)


def _gep(pointer, indices, inbounds=False):
    return floating.fold_gep(pointer, indices, inbounds)


def _floor(value):
    immediate = floating.float_immediate(value)
    if immediate is None:
        return None
    fmt = floating.format_for_type(value.type)
    exact = fmt.encode(immediate)
    if not exact or exact.is_special:
        return floating.constant(value.type, exact)
    num, den = exact.as_integer_ratio()
    return floating.constant(value.type, num // den)


@dataclass(frozen=True)
class _Operation:
    arity: int
    fold: Callable
    lanes: tuple = ()

    def evaluate(self, args):
        args = args[:self.arity]
        if not self.lanes:
            return self.fold(*args)
        vector = getattr(args[self.lanes[0]], 'type', None)
        if not isinstance(vector, ir.VectorType):
            return self.fold(*args)
        vectors = [args[index] for index in self.lanes]
        if any(not isinstance(value.type, ir.VectorType) or value.type.count != vector.count
               for value in vectors):
            return None
        operands = [_elements(value) for value in vectors]
        if any(lanes is None for lanes in operands):
            return None
        lanes = []
        for values in zip(*operands):
            scalar = list(args)
            for index, value in zip(self.lanes, values):
                scalar[index] = value
            if isinstance(scalar[-1], ir.VectorType):
                scalar[-1] = scalar[-1].element  # The destination of a lane-wise cast.
            result = self.fold(*scalar)
            if result is None:
                return None
            lanes.append(result)
        return ir.Constant(ir.VectorType(lanes[0].type, vector.count), lanes)


_INTEGER_BINARY = {
    'add': lambda a, b, width: a + b,
    'sub': lambda a, b, width: a - b,
    'mul': lambda a, b, width: a * b,
    'and_': lambda a, b, width: a & b,
    'or_': lambda a, b, width: a | b,
    'xor': lambda a, b, width: a ^ b,
    'sdiv': partial(_divide, signed=True, remainder=False),
    'udiv': partial(_divide, signed=False, remainder=False),
    'srem': partial(_divide, signed=True, remainder=True),
    'urem': partial(_divide, signed=False, remainder=True),
    'shl': partial(_shift, direction='left'),
    'ashr': partial(_shift, direction='arithmetic'),
    'lshr': partial(_shift, direction='logical'),
}
_FLOAT_BINARY = ('fadd', 'fsub', 'fmul', 'fdiv', 'frem')

_FOLDERS = {
    **{op: _Operation(2, partial(_integer_binary, function), (0, 1))
       for op, function in _INTEGER_BINARY.items()},
    **{op: _Operation(2, partial(_float_binary, op), (0, 1)) for op in _FLOAT_BINARY},
    **{f'{prefix}{op}_with_overflow': _Operation(2, partial(_overflow, function, signed=prefix == 's'))
       for prefix in ('s', 'u')
       for op, function in (('add', operator.add), ('sub', operator.sub), ('mul', operator.mul))},
    'neg': _Operation(1, partial(_integer_unary, operator.neg), (0,)),
    'not_': _Operation(1, partial(_integer_unary, operator.invert), (0,)),
    'fneg': _Operation(1, _float_negate, (0,)),
    'icmp_signed': _Operation(3, partial(_integer_compare, signed=True), (1, 2)),
    'icmp_unsigned': _Operation(3, partial(_integer_compare, signed=False), (1, 2)),
    'fcmp_ordered': _Operation(3, partial(_float_compare, ordered=True), (1, 2)),
    'fcmp_unordered': _Operation(3, partial(_float_compare, ordered=False), (1, 2)),
    'trunc': _Operation(2, _integer_cast, (0,)),
    'zext': _Operation(2, _integer_cast, (0,)),
    'sext': _Operation(2, partial(_integer_cast, signed=True), (0,)),
    'sitofp': _Operation(2, _float_cast, (0,)),
    'uitofp': _Operation(2, partial(_float_cast, source_unsigned=True), (0,)),
    'fptosi': _Operation(2, _float_cast, (0,)),
    'fptoui': _Operation(2, partial(_float_cast, target_unsigned=True), (0,)),
    'fpext': _Operation(2, _float_cast, (0,)),
    'fptrunc': _Operation(2, _float_cast, (0,)),
    'inttoptr': _Operation(2, _int_to_pointer, (0,)),
    'ptrtoint': _Operation(2, floating.fold_pointer_to_integer, (0,)),
    'bitcast': _Operation(2, _bitcast),
    'extract_value': _Operation(2, _extract_value),
    'insert_value': _Operation(3, _insert_value),
    'extract_element': _Operation(2, _extract_element),
    'insert_element': _Operation(3, _insert_element),
    'shuffle_vector': _Operation(3, _shuffle),
    'select': _Operation(3, _select, (0, 1, 2)),
}


def _bit_count(function, value, zero_is_poison=None):
    immediate = floating.integer_immediate(value)
    if immediate is None:
        return None
    width = value.type.width
    bits = _bits(immediate, width)
    if bits == 0 and zero_is_poison is not None and constant_condition(zero_is_poison) is not False:
        return None
    result = function(bits, width)
    return None if result is None else ir.Constant(value.type, result)


def _byte_swap(bits, width):
    # LLVM's bswap operands are multiples of 16 bits.
    if width % 16 == 0:
        return int.from_bytes(bits.to_bytes(width // 8, 'little'), 'big')
    return None


_INTRINSICS = {
    'floor': _floor,
    'bswap': partial(_bit_count, _byte_swap),
    'ctpop': partial(_bit_count, lambda bits, width: bits.bit_count()),
    'ctlz': partial(_bit_count, lambda bits, width: width - bits.bit_length()),
    'cttz': partial(_bit_count, lambda bits, width: (bits & -bits).bit_length() - 1 if bits else width),
}


def _intrinsic(callee):
    if not isinstance(callee, ir.Function):
        return None
    namespace, _, name = callee.name.partition('.')
    return _INTRINSICS.get(name.partition('.')[0]) if namespace == 'llvm' else None


def fold_instruction(operation, args, *, inbounds=False):
    """Return a materialized result, or None when runtime evaluation is needed."""
    if operation == 'gep':
        return _gep(*args[:3]) if len(args) >= 3 else _gep(*args[:2], inbounds=inbounds)
    if operation == 'call':
        fold = _intrinsic(args[0])
        return None if fold is None else fold(*args[1])
    entry = _FOLDERS.get(operation)
    return None if entry is None else entry.evaluate(args)


def can_fold(operation, args):
    if operation == 'call':
        return _intrinsic(args[0]) is not None
    return operation in _FOLDERS or operation == 'gep'


def constant_condition(value):
    """Read an i1 constant as a branch decision."""
    immediate = floating.integer_immediate(value)
    if immediate is None or value.type.width != 1:
        return None
    return bool(immediate & 1)


_ZERO = object()


def constant_key(value):
    """Identity of a known value for dataflow joins, including signed zero."""
    if isinstance(value, ir.GlobalValue):
        return (value.type, value.get_reference())
    if not isinstance(value, ir.Constant) or value.constant is ir.Undefined:
        return None
    if isinstance(value, ir.FormattedConstant) and value.constant in ('undef', 'poison'):
        return None

    typ = value.type
    if isinstance(typ, ir.IntType):
        immediate = floating.integer_immediate(value)
        if immediate is None:
            return None
        bits = _bits(immediate, typ.width)
        return (typ, bits or _ZERO)
    fmt = floating.format_for_type(typ)
    if fmt is not None:
        immediate = floating.float_immediate(value)
        return None if immediate is None else (typ, fmt.encode(immediate).bits or _ZERO)
    if value.constant is None:
        return (typ, _ZERO)
    if isinstance(value.constant, bytearray):
        return (typ, bytes(value.constant) if any(value.constant) else _ZERO)
    if isinstance(value.constant, (tuple, list)):
        keys = tuple(map(constant_key, value.constant))
        if None in keys:
            return None
        if all(bits is _ZERO for _, bits in keys):
            return (typ, _ZERO)
        if isinstance(typ, ir.ArrayType) and typ.element == ir.IntType(8):
            return (typ, bytes(0 if bits is _ZERO else bits for _, bits in keys))
        return (typ, keys)
    return (typ, value.get_reference())


class LLVMConstantOperations:
    """Shared constant evaluation for LLVM emission and compile-time-only lowering."""

    infer_result_type = staticmethod(infer_result_type)
    can_fold_constant = staticmethod(can_fold)
    constant_key = staticmethod(constant_key)
    constant_condition = staticmethod(constant_condition)
    project_storage = staticmethod(storage_projection)
    is_link_time_constant = staticmethod(is_link_time_constant)

    def fold_constant(self, operation, args, kwargs):
        return fold_instruction(operation, args, inbounds=kwargs.get('inbounds', False))

    def convert_float(self, value, target, *, source_unsigned=False,
                      target_unsigned=False, target_bool=False, emitter=None):
        return floating.convert(
            self if emitter is None else emitter, value, target,
            source_unsigned=source_unsigned, target_unsigned=target_unsigned, target_bool=target_bool,
        )
