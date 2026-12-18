"""Loop else clauses own their cleanup and target the enclosing loop."""

import unittest

from pythoc import compile, consume, defer, i32, linear, ptr, void


@compile
def increment(result: ptr[i32]) -> void:
    result[0] += 1


@compile
def values() -> i32:
    i: i32 = 0
    while i < 3:
        i += 1
        yield i


@compile
def while_else(stop: i32) -> i32:
    result: i32 = 0
    while stop:
        break
    else:
        defer(increment, ptr(result))
    return result


@compile
def yield_else(stop: i32) -> i32:
    result: i32 = 0
    for value in values():
        if stop:
            break
    else:
        defer(increment, ptr(result))
    return result


@compile
def constant_else(stop: i32) -> i32:
    result: i32 = 0
    for value in (1, 2):
        if stop:
            break
    else:
        defer(increment, ptr(result))
    return result


@compile
def release(result: ptr[i32], token: linear) -> void:
    consume(token)
    result[0] += 1


@compile
def linear_else(stop: i32) -> i32:
    result: i32 = 0
    token = linear()
    while stop:
        consume(token)
        break
    else:
        defer(release, ptr(result), token)
    return result


@compile
def break_from_inner_else() -> i32:
    trace: i32 = 0
    for value in values():
        while value < 0:
            break
        else:
            trace += value
            break
    else:
        trace += 100
    return trace


@compile
def continue_from_inner_else() -> i32:
    trace: i32 = 0
    for value in (1, 2, 3, 4):
        for inner in values():
            if inner == value:
                break
            if inner == 2:
                continue
        else:
            continue
        trace += value
    return trace


class TestLoopElseScope(unittest.TestCase):
    def test_defer_runs_only_on_exhaustion_before_next_statement(self):
        for loop in (while_else, yield_else, constant_else):
            with self.subTest(loop=loop):
                self.assertEqual(loop(0), 1)
                self.assertEqual(loop(1), 0)

    def test_each_path_consumes_the_same_token_once(self):
        self.assertEqual(linear_else(0), 1)
        self.assertEqual(linear_else(1), 0)

    def test_inner_while_else_break_skips_outer_else(self):
        self.assertEqual(break_from_inner_else(), 1)

    def test_inner_for_else_continues_outer_iteration(self):
        self.assertEqual(continue_from_inner_else(), 6)


if __name__ == '__main__':
    unittest.main()
