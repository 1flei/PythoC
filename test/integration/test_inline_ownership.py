"""Expansion aliases retain the ownership path of projected values."""

from contextlib import redirect_stderr
from io import StringIO
import unittest

from pythoc import array, compile, consume, i32, inline, linear, ptr, struct
from pythoc.build.output_manager import flush_all_pending_outputs
from pythoc.session import CompileSession
from test.utils.test_utils import DeferredTestCase


@compile
class Pair:
    first: linear
    second: linear


@compile
class Nested:
    pair: Pair
    tail: linear


@compile
def take_native(token: linear) -> i32:
    consume(token)
    return 7


@inline
def take_inline(token: linear) -> i32:
    consume(token)
    return 7


@inline
def return_inline(token: linear) -> linear:
    return token


@compile
def take_yield(token: linear) -> i32:
    consume(token)
    yield 7


@inline
def take_collector(*tokens: struct[linear]) -> i32:
    consume(tokens[0])
    return 7


@inline
def take_untyped_collector(*tokens, **named):
    consume(tokens[0])
    consume(named['tail'])


@inline
def take_nested_collector(*tokens):
    consume(tokens[0][0])


@inline
def write_fixed(value):
    ptr(value)[0] = 11


@inline
def write_collectors(*values, **named):
    ptr(values[0])[0] = 11
    ptr(named['value'])[0] = 12
    return values[0] * 10 + named['value']


@inline
def forward_fixed(*values):
    write_fixed(*values)


@inline
def write_pointee(*values):
    values[0][0] = 15


@inline
def write_array(values):
    values[0] = 8


@inline
def forward_arrays(*values, **named):
    write_array(*values)
    write_array(named['items'])


@compile
def forward_yield_array(*values):
    write_array(*values)
    yield values[0][0]


@inline
def discard_arguments(*values, **named):
    pass


@compile
def native_void() -> None:
    pass


@inline
def inline_void():
    pass


@compile
def next_index(calls: ptr[i32]) -> i32:
    calls[0] += 1
    return 0


@compile
def caller_places() -> i32:
    a: i32 = 10
    items: array[i32, 1] = (10,)
    calls: i32 = 0
    copies = write_collectors(items[next_index(ptr(calls))], value=a)
    write_fixed(a)
    forward_fixed(a)
    if copies != 122 or calls != 1:
        return -1
    result = a * 100 + items[0]
    write_pointee(ptr(a))
    return result if a == 15 else -2


@compile
def caller_arrays() -> i32:
    direct: array[i32, 1] = (1,)
    positional: array[i32, 1] = (2,)
    keyword: array[i32, 1] = (3,)
    yielded: array[i32, 1] = (4,)
    write_array(direct)
    forward_arrays(positional, items=keyword)
    for value in forward_yield_array(yielded):
        if value != 8:
            return -1
    discard_arguments(None, value=None)
    return direct[0] * 1000 + positional[0] * 100 + keyword[0] * 10 + yielded[0]


@compile
def native_field() -> i32:
    owner: Pair = (linear(), linear())
    result = take_native(owner.first)
    consume(owner.second)
    return result


@compile
def inline_field() -> i32:
    owner: Pair = (linear(), linear())
    result = take_inline(owner.first)
    consume(owner.second)
    return result


@compile
def inline_nested_field() -> i32:
    owner: Nested = ((linear(), linear()), linear())
    result = take_inline(owner.pair.second)
    consume(owner.pair.first)
    consume(owner.tail)
    return result


@compile
def closure_field() -> i32:
    def take(token: linear) -> i32:
        consume(token)
        return 7

    owner: Pair = (linear(), linear())
    result = take(owner.first)
    consume(owner.second)
    return result


@compile
def yield_field() -> i32:
    owner: Pair = (linear(), linear())
    result: i32 = 0
    for value in take_yield(owner.first):
        result = value
    consume(owner.second)
    return result


@compile
def returned_field() -> i32:
    owner: Pair = (linear(), linear())
    token = return_inline(owner.first)
    consume(token)
    consume(owner.second)
    return 7


@compile
def collector_field() -> i32:
    owner: Pair = (linear(), linear())
    result = take_collector(owner.first)
    consume(owner.second)
    return result


@compile
def iteration_fields() -> i32:
    owner: Pair = (linear(), linear())
    result: i32 = 0
    for token in (owner.first, owner.second):
        consume(token)
        result += 1
    return result


class InlineOwnershipTest(DeferredTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        flush_all_pending_outputs()

    def test_inline_field_matches_native_call(self):
        self.assertEqual(native_field(), 7)
        self.assertEqual(inline_field(), 7)

    def test_nested_field_keeps_its_entire_path(self):
        self.assertEqual(inline_nested_field(), 7)

    def test_closure_argument_keeps_its_field_path(self):
        self.assertEqual(closure_field(), 7)

    def test_yield_argument_keeps_its_field_path(self):
        self.assertEqual(yield_field(), 7)

    def test_returned_field_acquires_its_own_owner(self):
        self.assertEqual(returned_field(), 7)

    def test_typed_collector_keeps_the_element_path(self):
        self.assertEqual(collector_field(), 7)

    def test_untyped_collectors_bind_independent_values(self):
        self.assertEqual(caller_places(), 1010)

    def test_untyped_collectors_use_the_same_array_decay_as_fixed_parameters(self):
        self.assertEqual(caller_arrays(), 8888)

    def test_untyped_collectors_reject_void_at_the_argument_expression(self):
        output = StringIO()
        with (CompileSession(), redirect_stderr(output),
              self.assertRaisesRegex(TypeError, 'returns void')):
            @compile(suffix='positional_void_argument')
            def positional_void() -> None:
                discard_arguments(
                    native_void()
                )

            flush_all_pending_outputs()
        line = positional_void.__wrapped__.__code__.co_firstlineno + 3
        self.assertRegex(output.getvalue(), rf'\[test_inline_ownership.py:{line}:\d+\]')

        output = StringIO()
        with (CompileSession(), redirect_stderr(output),
              self.assertRaisesRegex(TypeError, 'returns void')):
            @compile(suffix='keyword_void_argument')
            def keyword_void() -> None:
                discard_arguments(
                    value=inline_void()
                )

            flush_all_pending_outputs()
        line = keyword_void.__wrapped__.__code__.co_firstlineno + 3
        self.assertRegex(output.getvalue(), rf'\[test_inline_ownership.py:{line}:\d+\]')

    def test_untyped_collectors_move_each_owner_once(self):
        with CompileSession():
            @compile(suffix='untyped_collector_move')
            def moved_fields() -> i32:
                owner: Pair = (linear(), linear())
                take_untyped_collector(owner.first, tail=owner.second)
                token = linear()
                take_nested_collector((token,))
                return 7

            self.assertEqual(moved_fields(), 7)

        with CompileSession(), self.assertRaisesRegex(RuntimeError, 'already consumed'):
            @compile(suffix='untyped_collector_reuse')
            def reused_field() -> i32:
                owner: Pair = (linear(), linear())
                take_untyped_collector(owner.first, tail=owner.second)
                consume(owner.second)
                return 7

            flush_all_pending_outputs()

    def test_constant_iteration_transfers_each_field_once(self):
        self.assertEqual(iteration_fields(), 2)

    def test_inline_does_not_consume_the_sibling_field(self):
        with CompileSession(), self.assertRaisesRegex(RuntimeError, 'not consumed'):
            @compile(suffix='inline_owned_sibling_leak')
            def missing_sibling() -> i32:
                owner: Pair = (linear(), linear())
                return take_inline(owner.first)

            flush_all_pending_outputs()

    def test_consumed_source_field_cannot_be_reused(self):
        with CompileSession(), self.assertRaisesRegex(
                RuntimeError, r"Linear token 'owner\.pair\.first' already consumed") as caught:
            @compile(suffix='inline_owned_field_reuse')
            def reused_field() -> i32:
                owner: Nested = ((linear(), linear()), linear())
                result = take_inline(owner.pair.first)
                consume(owner.pair.first)
                consume(owner.pair.second)
                consume(owner.tail)
                return result

            flush_all_pending_outputs()
        transfer_line = reused_field.__wrapped__.__code__.co_firstlineno + 3
        self.assertRegex(str(caught.exception),
                         rf'test_inline_ownership.py:{transfer_line}:\d+: ownership was consumed or transferred here')

    def test_returned_field_cannot_be_consumed_twice(self):
        with CompileSession(), self.assertRaisesRegex(RuntimeError, 'already consumed'):
            @compile(suffix='inline_returned_field_reuse')
            def reused_result() -> i32:
                owner: Pair = (linear(), linear())
                token = return_inline(owner.first)
                consume(token)
                consume(token)
                consume(owner.second)
                return 7

            flush_all_pending_outputs()

    def test_iteration_cannot_transfer_the_same_field_twice(self):
        output = StringIO()
        with CompileSession(), redirect_stderr(output), self.assertRaisesRegex(
                RuntimeError, "Linear token 'owner.first' already consumed"):
            @compile(suffix='iteration_owned_field_reuse')
            def repeated_field() -> i32:
                owner: Pair = (linear(), linear())
                for token in (owner.first, owner.first):
                    consume(token)
                consume(owner.second)
                return 7

            flush_all_pending_outputs()
        loop = repeated_field.__wrapped__.__code__.co_firstlineno + 3
        self.assertIn(f'[test_inline_ownership.py:{loop}:31]', output.getvalue())
        self.assertIn(f'test_inline_ownership.py:{loop}:18: ownership was consumed or transferred here',
                      output.getvalue())


if __name__ == '__main__':
    unittest.main()
