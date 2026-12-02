"""poly checks refinement overloads over evaluated arguments."""

from __future__ import annotations

from contextlib import redirect_stderr
from io import StringIO
import unittest

from pythoc import (
    bool, compile, consume, enum, f64, i32, inline, linear, poly, refine, refined, static, struct,
)
from pythoc.build.output_manager import flush_all_pending_outputs
from pythoc.session import CompileSession
from pythoc.type_descriptor import same_type
from test.utils.test_utils import DeferredTestCase


@compile
class Counts:
    inputs: static[i32] = 0
    positive: static[i32] = 0
    even: static[i32] = 0


@compile
def count_input(n: i32) -> i32:
    Counts.inputs += 1
    return n


@compile
def is_positive(n: i32) -> bool:
    Counts.positive += 1
    return n > 0


@compile
def is_even(n: i32) -> bool:
    Counts.even += 1
    return n % 2 == 0


Positive = refined[is_positive]
Even = refined[i32, is_even]
PositiveEven = refined[i32, is_positive, is_even]


@compile
def ordinary(n: i32) -> i32:
    return 1


@compile
def positive(n: Positive) -> i32:
    return 2


@compile
def even(n: Even) -> i32:
    return 3


dispatch = poly(positive, even).append(ordinary)
template_fallback = poly(positive).append_template(
    lambda T: ordinary if T is i32 else NotImplemented)


@compile
def checked(n: i32) -> i32:
    Counts.inputs = 0
    Counts.positive = 0
    Counts.even = 0
    result = dispatch(count_input(n))
    return result * 1000 + Counts.inputs * 100 + Counts.positive * 10 + Counts.even


@compile
def already_positive() -> i32:
    for proof in refine(i32(4), is_positive):
        Counts.positive = 0
        Counts.even = 0
        return dispatch(proof) * 100 + Counts.positive * 10 + Counts.even
    return -1


@compile
def with_template(n: i32) -> i32:
    return template_fallback(n)


@compile
def mark_positive(n: Positive) -> None:
    Counts.inputs = 1


@inline
def mark_other(n: i32) -> None:
    Counts.inputs = 2


mark = poly(mark_positive).append_template(lambda T: mark_other)


@compile
def checked_void(n: i32) -> i32:
    mark(n)
    return Counts.inputs


@compile
def both(n: PositiveEven, m: Even) -> i32:
    return 9


@compile
def neither(n: i32, m: i32) -> i32:
    return 1


two_args = poly(neither, both)


@compile
def checked_pair(n: i32, m: i32) -> i32:
    Counts.positive = 0
    Counts.even = 0
    result = two_args(n, m)
    return result * 100 + Counts.positive * 10 + Counts.even


@compile
def positive_even(n: PositiveEven) -> i32:
    return 4


weakened_fallback = poly(ordinary, positive_even)
proof_fallback = poly(positive, positive_even)


@compile
def check_only_missing_predicate(n: i32) -> i32:
    for proof in refine(n, is_positive):
        Counts.positive = 0
        Counts.even = 0
        result = weakened_fallback(proof)
        return result * 100 + Counts.positive * 10 + Counts.even
    return -1


@compile
def checked_with_exact_proof(n: i32) -> i32:
    for proof in refine(n, is_positive):
        return proof_fallback(proof)
    return -1


@compile
def small_positive(n: Positive) -> bool:
    return n < 5


SmallPositive = refined[Positive, small_positive]
Tagged = refined[i32, 'poly_input_proof']
TaggedPositive = refined[i32, is_positive, 'poly_input_proof']


@compile
def nested(n: SmallPositive) -> i32:
    return 7


@compile
def tagged(n: TaggedPositive) -> i32:
    return 8


with_nested = poly(ordinary, nested)
with_tag = poly(tagged).append_template(
    lambda T: ordinary if same_type(T, i32) or same_type(T, Tagged) else NotImplemented)


@compile
def checked_nested(n: i32) -> i32:
    return with_nested(n)


@compile
def checked_tag(n: i32) -> i32:
    proof = Tagged(n)
    return with_tag(n) * 10 + with_tag(proof)


@compile
def ordered(lo: i32, hi: i32) -> bool:
    return lo <= hi


Pair = struct['lo': i32, 'hi': i32]
Ordered = refined[ordered]


@compile
def read_range(pair: Ordered) -> i32:
    return pair.hi - pair.lo


@compile
def invalid_range(pair: Pair) -> i32:
    return -1


range_size = poly(invalid_range, read_range)


@compile
def checked_range(lo: i32, hi: i32) -> i32:
    pair: Pair = (lo, hi)
    return range_size(pair)


@enum(i32)
class Input:
    Absent: None
    Present: i32


@compile
def is_absent(value: Input) -> bool:
    return value[0] == Input.Absent


@compile
def handle_absent(value: refined[is_absent]) -> i32:
    return -1


@compile
def handle_present(value: Input) -> i32:
    match value:
        case (Input.Present, item):
            return item
        case Input.Absent:
            return -2


handle_input = poly(handle_absent, handle_present)


@compile
def checked_enum(present: bool) -> i32:
    if present:
        return handle_input(Input(Input.Present, 7))
    return handle_input(Input(Input.Absent))


@enum(i32)
class Number:
    Integer: i32
    Real: f64


@compile
def is_sentinel(value: Number) -> bool:
    match value:
        case (Number.Integer, n):
            return n == -1
        case Number.Real:
            return False


@compile
def sentinel(value: refined[is_sentinel]) -> i32:
    return 10


@compile
def real_number(value: f64) -> i32:
    return 11


number_dispatch = poly(sentinel, positive, ordinary, real_number)


@compile
def checked_number(kind: i32) -> i32:
    if kind == 0:
        return number_dispatch(Number(Number.Integer, -1))
    if kind == 1:
        return number_dispatch(Number(Number.Integer, 5))
    return number_dispatch(Number(Number.Real, 2.5))


@compile
def fib_is_zero(n: i32) -> bool:
    return n == 0


@compile
def fib_is_one(n: i32) -> bool:
    return n == 1


@compile
def fib_zero(n: refined[fib_is_zero]) -> i32:
    return 0


@compile
def fib_one(n: refined[fib_is_one]) -> i32:
    return 1


fib = poly(fib_zero, fib_one)


@compile
def fib_step(n: i32) -> i32:
    return fib(n - 1) + fib(n - 2)


fib.append(fib_step)


@compile
def run_fib(n: i32) -> i32:
    return fib(n)


@compile
class Owner:
    payload: i32
    token: linear


@compile
def release_positive(n: Positive, owner: Owner) -> i32:
    consume(owner.token)
    return owner.payload + n


@compile
def release_other(n: i32, owner: Owner) -> i32:
    consume(owner.token)
    return owner.payload


release = poly(release_other, release_positive)


@compile
def checked_owner(n: i32) -> i32:
    owner: Owner = (10, linear())
    return release(n, owner)


class PolyRefinedTest(DeferredTestCase):
    def test_latest_matching_predicate_and_fallback(self):
        for value, expected in ((4, 3101), (3, 2111), (-1, 1111)):
            with self.subTest(value=value):
                self.assertEqual(checked(value), expected)

    def test_exact_proof_skips_predicates(self):
        self.assertEqual(already_positive(), 200)
        self.assertIs(dispatch.resolve(Positive), positive)

    def test_template_can_supply_fallback(self):
        self.assertEqual((with_template(3), with_template(-3)), (2, 1))

    def test_void_dispatch_with_inline_fallback(self):
        self.assertEqual((checked_void(3), checked_void(-3)), (1, 2))

    def test_multiple_arguments_and_predicates_short_circuit(self):
        self.assertEqual(checked_pair(4, 2), 912)
        self.assertEqual(checked_pair(4, 3), 112)
        self.assertEqual(checked_pair(-4, 2), 110)

    def test_existing_predicate_is_not_checked_again(self):
        self.assertEqual((check_only_missing_predicate(4), check_only_missing_predicate(3)),
                         (401, 101))

    def test_stronger_proof_can_specialize_an_exact_overload(self):
        self.assertEqual((checked_with_exact_proof(4), checked_with_exact_proof(3)), (4, 2))

    def test_nested_refinements_and_required_tags(self):
        self.assertEqual((checked_nested(3), checked_nested(5), checked_nested(-3)), (7, 1, 1))
        self.assertEqual((checked_tag(3), checked_tag(-3)), (18, 11))

    def test_multi_parameter_predicate_checks_struct_fields(self):
        self.assertEqual((checked_range(2, 7), checked_range(7, 2)), (5, -1))

    def test_predicate_can_dispatch_on_an_enum_value(self):
        self.assertEqual((checked_enum(False), checked_enum(True)), (-1, 7))

    def test_enum_payload_dispatch_can_handle_a_failed_whole_value_guard(self):
        self.assertEqual((checked_number(0), checked_number(1), checked_number(2)),
                         (10, 2, 11))

    def test_recursive_fibonacci_dispatches_base_cases_by_refinement(self):
        self.assertEqual([run_fib(n) for n in (0, 1, 2, 3, 10)], [0, 1, 1, 2, 55])

    def test_unrelated_owner_moves_only_on_selected_branch(self):
        self.assertEqual((checked_owner(4), checked_owner(-4)), (14, 10))

    def test_requires_fallback_for_failed_predicates(self):
        op = poly(positive)
        output = StringIO()
        with CompileSession(), redirect_stderr(output), self.assertRaisesRegex(
                TypeError, r'requires a fallback for \(i32\)'):
            @compile(suffix='missing_refinement_fallback')
            def invalid(value: i32) -> i32:
                return op(value)

            flush_all_pending_outputs()
        line = invalid.__wrapped__.__code__.co_firstlineno + 2
        self.assertIn(f'[test_poly_refined.py:{line}:11]', output.getvalue())

    def test_rejects_inconsistent_returns(self):
        with CompileSession(), self.assertRaisesRegex(TypeError, 'inconsistent return types'):
            @compile(suffix='inconsistent_refinement_result')
            def guarded(value: Positive) -> f64:
                return f64(value)

            op = poly(ordinary, guarded)

            @compile(suffix='inconsistent_refinement_result')
            def invalid(value: i32) -> i32:
                return op(value)

            flush_all_pending_outputs()

    def test_predicate_cannot_consume_an_argument_needed_by_the_dispatch(self):
        with CompileSession(), self.assertRaisesRegex(RuntimeError, 'already consumed'):
            @compile(suffix='consuming_guard')
            def consumes_owner(owner: Owner) -> bool:
                consume(owner.token)
                return owner.payload > 0

            @compile(suffix='consuming_guard')
            def fallback(owner: Owner) -> i32:
                consume(owner.token)
                return 0

            @compile(suffix='consuming_guard')
            def guarded(owner: refined[consumes_owner]) -> i32:
                return fallback(owner)

            op = poly(guarded, fallback)

            @compile(suffix='consuming_guard')
            def invalid() -> i32:
                owner: Owner = (7, linear())
                return op(owner)

            flush_all_pending_outputs()


if __name__ == '__main__':
    unittest.main()
