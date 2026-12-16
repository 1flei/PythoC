"""Run this module through a symlink to check both source paths."""

import ast

from pythoc import compile, i32, meta


@compile
def answer() -> i32:
    return generated()


generated = meta.compile_generated(meta.func(
    'generated', [], i32, [ast.Return(ast.Constant(42))],
    source_file=__file__))


if __name__ == '__main__':
    assert answer._binding.group_key == generated._binding.group_key
    assert answer() == 42
