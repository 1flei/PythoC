"""Two generic functions shared by independent compiler processes."""

from __future__ import annotations

from pythoc import compile


def identity(T):
    @compile(suffix=(T,))
    def identity(value: T) -> T:
        return value

    return identity


def increment(T):
    @compile(suffix=(T,))
    def increment(value: T) -> T:
        return value + T(2)

    return increment
