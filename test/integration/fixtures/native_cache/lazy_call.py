"""Call a lazily imported specialization before and after a source edit."""

import os
import sys

from pythoc import compile, i32


def implementation():
    from operations import identity
    return identity(i32)


@compile
def calculate(a: i32) -> i32:
    return implementation()(a)


assert calculate(40) == int(os.environ['EXPECTED'])
assert ('operations' in sys.modules) == ('COLD' in os.environ)
