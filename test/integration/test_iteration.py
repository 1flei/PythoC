"""Typed counters, constant expansion and generator composition."""

from contextlib import redirect_stderr
from io import StringIO
import unittest

from pythoc import compile, i32, i64, poly, ptr, typeof, u32, u64
from pythoc.build import flush_all_pending_outputs
from pythoc.session import CompileSession
from pythoc.std.iteration import seq
from test.utils.test_utils import DeferredTestCase


def _expect_type(actual, expected):
    if actual is not expected:
        raise AssertionError(f'Expected {expected}, got {actual}')


@compile
def bound_types(a: i32, b: u32, c: i64, d: u64) -> i32:
    total: i32 = 0
    for i in seq(a):
        _expect_type(typeof(i), i32)
        total += i
    for i in seq(0, b):
        _expect_type(typeof(i), u32)
        total += i
    for i in seq(b, c):
        _expect_type(typeof(i), i64)
        total += i
    for i in seq(c, d):
        _expect_type(typeof(i), u64)
        total += i
    for i in seq(a, b):
        _expect_type(typeof(i), u32)
        total += i
    for i in seq(b, 3):
        _expect_type(typeof(i), u32)
        total += i
    return total


@compile
def wide_bounds(beg: u64, end: u64) -> u64:
    total: u64 = 0
    for i in seq(beg, end):
        total += i
    return total


@compile
def next_bound(calls: ptr[i32]) -> i32:
    calls[0] += 1
    return calls[0] * 2


@compile
def evaluated_once() -> i32:
    calls: i32 = 0
    total: i32 = 0
    for i in seq(next_bound(ptr(calls)), next_bound(ptr(calls))):
        total += i
    return calls * 10 + total


@compile
def declared_target(n: u32) -> i64:
    i: i64 = -1
    for i in seq(n):
        _expect_type(typeof(i), i64)
    return i


@compile
def first_indices(limit: u64) -> u64:
    total: u64 = 0
    for i in seq():
        if i == limit:
            break
        if i % 2 == 0:
            continue
        total += i
    else:
        return 999
    return total


@compile
def small_constants(n: u64) -> i32:
    total: i32 = 0
    for i in seq(n):
        total += i
    for i in seq(1, 4):
        total += (0, 10, 20, 30)[i]
    return total


@compile
def many_constants() -> i64:
    total: i64 = 0
    for i in seq(10000000):
        total += i
    return total


@compile
def partial_blocks(stop: i64) -> i64:
    total: i64 = 0
    for i in seq(-3, 100):
        if i == stop:
            break
        if i % 3 == 0:
            continue
        total += i
    else:
        total += 100
    return total


@compile
def ascending(beg: i32, end: i32) -> i64:
    total: i64 = 0
    for i in seq(beg, end, 1 + 2):
        _expect_type(typeof(i), i32)
        total += i
    return total


@compile
def descending(beg: u64, end: u64) -> u64:
    total: u64 = 0
    for i in seq(beg, end, -2):
        _expect_type(typeof(i), u64)
        total += i
    return total


@compile
def countdown(n: u32) -> u32:
    total: u32 = 0
    for i in seq(n, 0, -1):
        _expect_type(typeof(i), u32)
        total += i
    return total


@compile
def cross_zero(beg: i32, end: i32) -> i64:
    total: i64 = 0
    for i in seq(beg, end, -(1 << 31)):
        total += i
    return total


@compile
def stepped_constants(stop: i32) -> i64:
    total: i64 = 0
    for i in seq(4, 0, -2):
        total += (0, 1, 2, 3, 4)[i]
    for i in seq(200, -10, -3):
        if i == stop:
            break
        if i % 2 == 0:
            continue
        total += i
    else:
        total += 100
    return total


@compile
def squares(n: i32) -> i32:
    total: i32 = 0
    for x in (i * i for i in seq(n) if i % 2 == 0):
        total += x
    return total


def _repeat(T):
    @compile
    def twice(x: T) -> T:
        yield x
        yield x

    return twice


repeat = poly().append_template(_repeat)


@compile
def repeated(n: u64) -> u64:
    total: u64 = 0
    for x in repeat(n):
        total += x
    return total


class TestIteration(DeferredTestCase):
    def test_arithmetic_types(self):
        self.assertEqual(bound_types(1, 2, 3, 4), 9)
        self.assertEqual(declared_target(4), 3)

    def test_evaluate_bounds_once_in_source_order(self):
        self.assertEqual(evaluated_once(), 25)

    def test_wide_bounds(self):
        start = 2**64 - 4
        self.assertEqual(wide_bounds(start, start + 3), (3 * start + 3) % 2**64)
        self.assertEqual(wide_bounds(2**31 - 1, 2**31 + 1), 2**32 - 1)
        self.assertEqual(wide_bounds(5, 2), 0)

    def test_iota(self):
        self.assertEqual(first_indices(0), 0)
        self.assertEqual(first_indices(10), 25)

    def test_unrolling(self):
        self.assertEqual(small_constants(3), 63)
        self.assertEqual(many_constants(), 10000000 * 9999999 // 2)
        for stop in range(-3, 101):
            expected = sum(i for i in range(-3, stop) if i % 3)
            if stop == 100:
                expected += 100
            self.assertEqual(partial_blocks(stop), expected)

    def test_generator_expression(self):
        self.assertEqual(squares(10), 120)

    def test_poly_yield(self):
        self.assertEqual(repeated(2**40), 2**41)

    def test_runtime_bounds_with_constant_step(self):
        for start, end in [(0, 10), (10, 0), (-8, 5), (2**31 - 5, 2**31 - 1)]:
            self.assertEqual(ascending(start, end), sum(range(start, end, 3)))
        for start, end in [(7, 0), (8, 0), (3, 3), (0, 10), (2**64 - 1, 2**64 - 8)]:
            expected = sum(range(start, end, -2)) % 2**64
            self.assertEqual(descending(start, end), expected)
        self.assertEqual(countdown(10), 55)
        self.assertEqual(countdown(0), 0)
        self.assertEqual(cross_zero(2**31 - 1, -2**31), 2**31 - 2)
        self.assertEqual(cross_zero(-1, -2**31), -1)

    def test_negative_step_expansion(self):
        values = range(200, -10, -3)
        for stop in values:
            expected = sum(i for i in range(200, stop, -3) if i % 2)
            self.assertEqual(stepped_constants(stop), 6 + expected)
        self.assertEqual(stepped_constants(-10), 106 + sum(i for i in values if i % 2))

    def test_reject_runtime_step(self):
        with CompileSession(), redirect_stderr(StringIO()), self.assertRaisesRegex(
                TypeError, 'compile-time Python integer'):
            @compile
            def stepped(step: i32) -> i32:
                for i in seq(0, 10, step):
                    return i
                return 0

            flush_all_pending_outputs()


if __name__ == '__main__':
    unittest.main()
