"""Lazy entry point for standard library iteration."""

from .base import BuiltinFunction


class seq(BuiltinFunction):
    """Count from zero in u64 or iterate over [0, end) or [beg, end).

    seq(beg, end, step) accepts a nonzero compile-time Python integer step.
    Typed bounds follow arithmetic promotion. Python integer bounds allow
    bounded compile-time unrolling. Use range to force full unrolling.
    """

    @classmethod
    def get_name(cls):
        return 'seq'

    @classmethod
    def can_be_called(cls):
        return True

    @classmethod
    def handle_type_call(cls, visitor, func_ref, args, node):
        from ..std.iteration import _sequence
        return _sequence(visitor, func_ref, args, node)
