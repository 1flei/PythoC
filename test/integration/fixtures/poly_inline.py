"""Run poly in a fresh process with AOT or the build-time queue guard."""

from __future__ import annotations

import ast
from pathlib import Path
import sys

from pythoc import compile, enum, f64, i32, inline, meta, poly
from pythoc.build import compile_to_executable


@enum(i32)
class Input:
    Integer: i32
    Float: f64


@compile
def integer(value: i32) -> i32:
    return value


def floating_factory(T):
    if T is not f64:
        return NotImplemented

    @inline
    def floating(value: T) -> i32:
        return i32(value) * 10

    return floating


dispatch = poly(integer).append_template(floating_factory)


def identity(T):
    @compile(suffix=(T,))
    def identity(value: T) -> T:
        return value

    return identity


@meta.compile_factory
def add_one_factory(T):
    return meta.func('add_one', [('value', T)], T, ast.parse('return value + 1').body)


forward = poly().append_template(identity)
add_one = poly().append_template(add_one_factory)

if '--prepare' in sys.argv:
    specialized_identity = forward.resolve(i32)
    specialized_add_one = add_one.resolve(i32)
    assert specialized_identity is forward.resolve(i32)
    assert specialized_add_one is add_one_factory(i32)


@compile
def main() -> i32:
    result = dispatch(Input(Input.Integer, 7))
    result += dispatch(Input(Input.Float, 2.0))
    return i32(forward(add_one(result)) != 28)


if __name__ == '__main__':
    if '--aot' in sys.argv:
        compile_to_executable(str(Path.cwd() / 'native'))
    else:
        assert main() == 0
