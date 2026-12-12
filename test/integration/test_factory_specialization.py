"""Use regular Python factories to specialize native signatures and yield bodies."""

import unittest

from pythoc import array, compile, f64, i32, i64, u64
from test.utils.test_utils import DeferredTestCase


def array_last(T, size):
    @compile(suffix=(T, size))
    def last(value: T) -> T:
        result: array[T, size]
        for index in range(size):
            result[index] = value + T(index)
        return result[size - 1]

    return last


def constant(T):
    @compile(suffix=(T,))
    def value() -> T:
        return T(42)

    return value


def counter(T, count):
    @compile
    def values(start: T):
        index: T = start
        while index < start + T(count):
            yield index
            index += T(1)

    return values


@compile
def use_arrays() -> i32:
    short = array_last(i32, 2)(5)
    wide = array_last(i64, 4)(8)
    return short + i32(wide)


@compile
def use_return_types() -> f64:
    return f64(constant(i32)()) + constant(f64)() / 2.0


@compile
def collect() -> u64:
    total: u64 = 0
    for value in counter(i32, 2)(5):
        total += u64(value)
    for value in counter(u64, 3)(10):
        total += value
    return total


class FactorySpecializationTest(DeferredTestCase):
    def test_specialization_captures_type_and_array_size(self):
        self.assertEqual(use_arrays(), 17)

    def test_type_in_return_annotation_only(self):
        self.assertEqual(use_return_types(), 63.0)

    def test_yield_expansion_captures_types_and_values(self):
        self.assertEqual(collect(), 44)


if __name__ == '__main__':
    unittest.main()
