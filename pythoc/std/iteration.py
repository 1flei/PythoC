"""Integer iteration with compile-time expansion and typed inline loops.

seq() counts from zero in u64. Bounded sequences use the arithmetic type of
their bounds. The optional step is a nonzero compile-time Python integer.
Python integer bounds allow full or partial unrolling. Use Python range
when the body requires a compile-time value on every iteration.
"""

from .. import compile, i64, i128, poly, seq, u64, u128
from ..builtin_entities import types
from ..logger import logger
from ..type_converter import get_base_type
from ..valueref import wrap_python_constant

__all__ = ['seq']

_UNROLL_LIMIT = 32
_BLOCK = 4


def _iota():
    @compile(diagnose_at_call=True)
    def iterate() -> u64:
        i: u64 = 0
        while True:
            yield i
            i += 1

    return iterate


def _bounded(Beg, End, Step):
    magnitude = abs(Step.get_constant_value())
    if magnitude == 1:
        @compile(diagnose_at_call=True)
        def unit(i: Beg, end: End, step) -> Beg:
            while (i < end if step > 0 else i > end):
                yield i
                i += step

        return unit

    U = getattr(types, f'u{Beg._bit_width}')
    stride = min(magnitude, (1 << Beg._bit_width) - 1)

    @compile(diagnose_at_call=True)
    def iterate(i: Beg, end: End, step) -> Beg:
        if (i < end if step > 0 else i > end):
            while True:
                yield i
                # Unsigned distance fits even across zero. Stop before a step
                # that would overshoot the end or wrap the counter.
                if (U(end) - U(i) if step > 0 else U(i) - U(end)) <= stride:
                    break
                i += step

    return iterate


def _blocked(Beg, Stop, Step, Tail):
    @compile(diagnose_at_call=True)
    def iterate(i: Beg, stop: Stop, step, tail) -> Beg:
        while i != stop:
            for offset in range(_BLOCK):
                yield i + offset * step
            i += _BLOCK * step
        for offset in range(tail):
            yield i + offset * step

    return iterate


_counters = poly().append_template(_iota).append_template(_bounded).append_template(_blocked)


def _constant_type(span, node):
    low, high = sorted((span[0], span[-1]))
    for T in (i64, u64, i128, u128):
        limit = 1 << (T._bit_width - int(T._is_signed))
        if (-limit if T._is_signed else 0) <= low and high < limit:
            return T
    logger.error('seq() bounds exceed the supported integer range', node=node, exc_type=ValueError)


def _sequence(visitor, func_ref, args, node):
    if len(args) > 3:
        logger.error('seq() accepts at most three arguments', node=node, exc_type=TypeError)
    if not args:
        return _counters.resolve().handle_call(visitor, func_ref, args, node)

    step = args[2] if len(args) == 3 else wrap_python_constant(1)
    if not step.is_pyconst() or type(step.get_python_value()) is not int:
        logger.error('seq() step must be a compile-time Python integer', node=node, exc_type=TypeError)
    if not step.get_python_value():
        logger.error('seq() step cannot be zero', node=node, exc_type=ValueError)

    beg, end = (wrap_python_constant(0), args[0]) if len(args) == 1 else args[:2]
    for bound in (beg, end):
        if bound.is_pyconst():
            integer = type(bound.get_python_value()) is int
        else:
            integer = getattr(get_base_type(bound.type_hint), '_is_integer', False)
        if not integer:
            logger.error('seq() requires integer bounds', node=node, exc_type=TypeError)

    if beg.is_pyconst() and end.is_pyconst():
        span = range(beg.get_python_value(), end.get_python_value(), step.get_python_value())
        if not span[_UNROLL_LIMIT:]:
            return wrap_python_constant(span)
        T = _constant_type(span, node)
        # The last block starts on a representable value even at the type limit.
        split = span[::_BLOCK][-1]
        tail = wrap_python_constant(len(range(split, span.stop, span.step)))
        counter = _counters.resolve(T, T, step.type_hint, tail.type_hint)
        bounds = (beg, wrap_python_constant(split), step, tail)
    else:
        beg, end, _ = visitor.type_converter.unify_binop_types(beg, end, node)
        counter = _counters.resolve(get_base_type(beg.type_hint), get_base_type(end.type_hint),
                                    step.type_hint)
        bounds = (beg, end, step)

    return counter.handle_call(visitor, func_ref, bounds, node)
