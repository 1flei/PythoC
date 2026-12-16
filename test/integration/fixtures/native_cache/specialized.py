import os
import sys
from pythoc import compile, i32
from pythoc.builtin_entities.pc_literal import pc_literal


def implementation():
    import model
    return model


version = os.environ['VERSION']


@compile(suffix=version)
def calculate(a: i32, b: i32 = 2) -> i32:
    return implementation().add(a, b)


result = calculate(40)
assert type(result) is pc_literal
assert result == int(os.environ['EXPECTED'])
assert calculate(a=40) == result and calculate.is_fast_bound()
assert ('model' in sys.modules) == ('COLD' in os.environ)
