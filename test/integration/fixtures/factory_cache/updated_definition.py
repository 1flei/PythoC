"""An edited physical template must invalidate its cached specializations."""

from __future__ import annotations

from pythoc import compile


def identity(T):
    @compile(suffix=(T,))
    def identity(value: T) -> T:
        return value + T(1)

    return identity


def increment(T):
    @compile(suffix=(T,))
    def increment(value: T) -> T:
        return value + T(2)

    return increment
