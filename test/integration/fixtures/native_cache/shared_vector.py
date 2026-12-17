"""Two uses of one class specialization share a transitive Vector dependency."""

import os

from pythoc import compile, compile_to_python_extension, i32, ptr
from pythoc.std.vector import Vector


def make_box(T):
    Values = Vector(T, 2)

    @compile(suffix=T)
    class Box:
        values: Values

        def count(self: ptr['Box']) -> i32:
            Values.init(ptr(self.values))
            result = Values.size(ptr(self.values))
            Values.destroy(ptr(self.values))
            return i32(result)

    return Box


Left = make_box(i32)
Right = make_box(i32)


@compile(suffix=os.environ['VERSION'])
def total() -> i32:
    a: Left
    b: Right
    return Left.count(ptr(a)) + Right.count(ptr(b))


compile_to_python_extension(total, output_path='boxes', module_name='boxes')
import boxes

assert boxes.total() == 0
