"""Yield calls preserve argument binding, evaluation order and diagnostics."""

import unittest

from pythoc import compile, consume, i32, inline, linear, nullptr, ptr, struct
from pythoc.build.output_manager import flush_all_pending_outputs
from pythoc.session import CompileSession
from test.utils.test_utils import DeferredTestCase


@compile
def step(count: ptr[i32]) -> i32:
    count[0] += 1
    return count[0]


@compile
def digits(a: i32, b: i32 = 8) -> i32:
    yield a * 10 + b


@inline
def optional_value(value: ptr[i32] = nullptr) -> i32:
    if value == nullptr:
        return 4
    return value[0]


@compile
def optional_values(value: ptr[i32] = nullptr) -> i32:
    yield optional_value(value)


def optional_generic(offset):
    @compile
    def optional_generic(value: ptr[i32] = nullptr) -> i32:
        yield optional_value(value) + offset

    return optional_generic


optional_specialization = optional_generic(1)


@compile
def typed_default_arguments() -> i32:
    supplied: i32 = 9
    result = optional_value()
    for item in optional_values():
        result = result * 10 + item
    for item in optional_values(value=ptr(supplied)):
        result = result * 10 + item
    for item in optional_specialization():
        result = result * 10 + item
    return result


@compile
def pair(count: ptr[i32]) -> struct[i32, i32]:
    return step(count), step(count)


@compile
def reordered_keywords() -> i32:
    count: i32 = 0
    total: i32 = 0
    for value in digits(b=step(ptr(count)), a=step(ptr(count))):
        total += value
    return total * 10 + count


@compile
def default_argument() -> i32:
    count: i32 = 0
    total: i32 = 0
    for value in digits(step(ptr(count))):
        total += value
    return total * 10 + count


@compile
def starred_arguments() -> i32:
    count: i32 = 0
    total: i32 = 0
    for value in digits(*pair(ptr(count))):
        total += value
    return total * 10 + count


@compile
def positional(*values: struct[i32, i32]) -> i32:
    yield values[0] * 10 + values[1]


@compile
def named(**values: struct['left': i32, 'right': i32]) -> i32:
    yield values.left * 10 + values.right


@compile
def typed_collectors() -> i32:
    count: i32 = 0
    total: i32 = 0
    for value in positional(step(ptr(count)), step(ptr(count))):
        total += value
    for value in named(right=step(ptr(count)), left=step(ptr(count))):
        total += value
    return total * 10 + count


@compile
def yield_closure_default() -> i32:
    count: i32 = 0

    def values(value: i32 = step(ptr(count))) -> i32:
        yield value

    total: i32 = 0
    for value in values():
        total += value
    for value in values():
        total += value
    return total * 10 + count


default_evaluations = []


def default():
    default_evaluations.append(1)
    return 8


def generic(T):
    @compile
    def generic(value: 'T' = default()) -> 'T':
        yield value

    return generic


generic_values = generic(i32)


@compile
def factory_defaults() -> i32:
    total: i32 = 0
    for value in generic_values():
        total += value
    for value in generic_values(value=3):
        total += value
    return total


@compile
def plain_closure_default() -> i32:
    count: i32 = 0

    def value(item: i32 = step(ptr(count))) -> i32:
        return item

    return (value() + value()) * 10 + count


@compile
def linear_values(*tokens: struct[linear]) -> i32:
    consume(tokens[0])
    yield 7


@compile
def linear_collector() -> i32:
    token = linear()
    total: i32 = 0
    for value in linear_values(token):
        total += value
    return total


class YieldCallArgumentsTest(DeferredTestCase):
    def test_reordered_keywords_evaluate_once_in_source_order(self):
        self.assertEqual(reordered_keywords(), 212)

    def test_default_argument_is_bound_without_extra_evaluation(self):
        self.assertEqual(default_argument(), 181)

    def test_null_pointer_defaults_keep_their_native_type(self):
        self.assertEqual(typed_default_arguments(), 4495)

    def test_starred_expression_is_evaluated_once(self):
        self.assertEqual(starred_arguments(), 122)

    def test_typed_varargs_and_kwargs_keep_argument_order(self):
        self.assertEqual(typed_collectors(), 554)

    def test_yield_closure_default_is_eager_at_definition(self):
        self.assertEqual(yield_closure_default(), 21)

    def test_factory_yield_keeps_definition_time_defaults(self):
        self.assertEqual(default_evaluations, [1])
        self.assertEqual(factory_defaults(), 11)
        self.assertEqual(default_evaluations, [1])

    def test_plain_closure_default_is_also_eager_at_definition(self):
        self.assertEqual(plain_closure_default(), 21)

    def test_linear_typed_collector_transfers_ownership_once(self):
        self.assertEqual(linear_collector(), 7)

    def test_linear_typed_collector_rejects_use_after_transfer(self):
        with CompileSession(), self.assertRaisesRegex(
                RuntimeError, 'already consumed'):
            @compile
            def values(*tokens: struct[linear]) -> i32:
                consume(tokens[0])
                yield 7

            @compile
            def main() -> i32:
                token = linear()
                total: i32 = 0
                for value in values(token):
                    total += value
                consume(token)
                return total

            flush_all_pending_outputs()

    def test_kwargs_splat_is_rejected_at_the_shared_call_boundary(self):
        with CompileSession(), self.assertRaisesRegex(
                TypeError, '\\*\\*kwargs splat in calls is not supported'):
            @compile
            def digits(a: i32, b: i32 = 8) -> i32:
                yield a * 10 + b

            @compile
            def main() -> i32:
                total: i32 = 0
                for value in digits(**{'a': i32(1), 'b': i32(2)}):
                    total += value
                return total

            flush_all_pending_outputs()


if __name__ == '__main__':
    unittest.main()
