"""Type factories specialize ordinary poly calls, including enum payloads."""

from __future__ import annotations

import ast
import unittest
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace

from pythoc import (
    compile, effect, enum, f64, i32, i64, inline, meta, poly, ptr, refined, static, typeof, u64,
)
from pythoc.build.output_manager import flush_all_pending_outputs
from pythoc.session import CompileSession
from pythoc.std.vector import Vector
from test.utils.test_utils import DeferredTestCase


def inc_scalar(T):
    if T not in (i32, i64, f64):
        return NotImplemented

    @inline
    def increment(x: T) -> T:
        return x + 1

    return increment


def inc_vector(P):
    V = getattr(P, 'pointee_type', None)
    if not hasattr(V, 'data'):
        return NotImplemented
    nested = hasattr(typeof(V.data).return_type.pointee_type, 'data')

    @inline
    def increment_elements(v: P) -> None:
        items = V.data(v)
        index: u64 = 0
        while index < V.size(v):
            if nested:
                inc(ptr(items[index]))
            else:
                items[index] = inc(items[index])
            index += 1

    return increment_elements


@compile
def inc_integer(x: i32) -> i32:
    return x + 10


def dereference_factory(T):
    if getattr(T, 'pointee_type', None) is None:
        return NotImplemented

    @inline
    def forward(value: T) -> i32:
        return pointer_dispatch(value[0])

    return forward


pointer_dispatch = poly(inc_integer).append_template(dereference_factory)


@compile
def run_pointer_forwarding(value: i32, depth: i32) -> i32:
    if depth == 0:
        return pointer_dispatch(value)
    one = ptr(value)
    if depth == 1:
        return pointer_dispatch(one)
    two = ptr(one)
    if depth == 2:
        return pointer_dispatch(two)
    return pointer_dispatch(ptr(two))


inc = poly().append_template(inc_scalar).append_template(inc_vector).append(inc_integer)
IntVec = Vector(i32, inline_capacity=1)
FloatVec = Vector(f64, inline_capacity=2)
IntRows = Vector(IntVec, inline_capacity=1)


@compile
def run_vectors() -> f64:
    ints: IntVec
    floats: FloatVec
    IntVec.init(ptr(ints))
    FloatVec.init(ptr(floats))
    IntVec.push_back(ptr(ints), 2)
    IntVec.push_back(ptr(ints), 3)
    FloatVec.push_back(ptr(floats), 0.5)
    inc(ptr(ints))
    inc(ptr(floats))
    result = (IntVec.get(ptr(ints), 0) + IntVec.get(ptr(ints), 1)
              + FloatVec.get(ptr(floats), 0))
    IntVec.destroy(ptr(ints))
    FloatVec.destroy(ptr(floats))
    return result


@compile
def run_rows() -> i32:
    rows: IntRows
    empty: IntVec
    IntRows.init(ptr(rows))
    IntVec.init(ptr(empty))
    IntRows.push_back(ptr(rows), empty)
    IntRows.push_back(ptr(rows), empty)
    data = IntRows.data(ptr(rows))
    IntVec.push_back(ptr(data[1]), 4)
    IntVec.push_back(ptr(data[1]), 5)
    inc(ptr(rows))
    total = IntVec.get(ptr(data[1]), 0) + IntVec.get(ptr(data[1]), 1)
    IntVec.destroy(ptr(data[0]))
    IntVec.destroy(ptr(data[1]))
    IntRows.destroy(ptr(rows))
    return total


@compile
class Counts:
    calls: static[i32] = 0


@compile
def next_integer() -> i64:
    Counts.calls += 1
    return 40


@compile
def run_scalar() -> f64:
    Counts.calls = 0
    total = inc(next_integer()) + inc(2) + inc(i32(1)) + inc(0.5)
    return total + Counts.calls * 100


@inline
def zero_arguments() -> i64:
    return 1


def unary_fallback(T):
    @inline
    def add_ten(value: T) -> i64:
        return i64(value) + 10

    return add_ten


def unary_override(T, /):
    if T is not i64:
        return NotImplemented

    @inline
    def add_twenty(value):
        return value + 20

    return add_twenty


def binary_ordered(A, B, /):
    scale = 10 if A is f64 and B is i64 else 100

    @inline
    def encode(left: A, right: B) -> i64:
        return i64(left) * scale + i64(right)

    return encode


arity_dispatch = (poly().append_template(lambda: zero_arguments)
                  .append_template(unary_fallback).append_template(unary_override)
                  .append_template(binary_ordered).append(inc_integer))


@compile
def run_arity_dispatch(which: i32) -> i64:
    if which == 0:
        return arity_dispatch()
    if which == 1:
        return arity_dispatch(2)
    if which == 2:
        return arity_dispatch(3.75)
    if which == 3:
        return arity_dispatch(i32(2))
    if which == 4:
        return arity_dispatch(3.75, 2)
    return arity_dispatch(2, 3.75)


Checked = refined[i32, 'poly_checked']


def checked_factory(T):
    if T is not Checked:
        return NotImplemented

    @inline
    def read_checked(value: T) -> i32:
        return i32(value) + 100

    return read_checked


checked_dispatch = poly(inc_integer).append_template(checked_factory)


@compile
def run_checked_dispatch(value: i32) -> i32:
    return checked_dispatch(value) + checked_dispatch(Checked(value))


@enum(i32)
class Number:
    Integer: i32
    Float: f64


def combine_payloads(A, B):
    if Number in (A, B):
        return NotImplemented
    result_type = f64 if f64 in (A, B) else i32

    @inline
    def combine(left: A, right: B) -> result_type:
        return f64(left) + right

    return combine


@compile
def combine_ints(a: i32, b: i32) -> f64:
    return f64(a * 10 + b)


combine = poly(combine_ints).append_template(combine_payloads)


@compile
def run_enum(left: i32, right: i32) -> f64:
    a: Number
    b: Number
    if left:
        a = Number(Number.Integer, 2)
    else:
        a = Number(Number.Float, 2.5)
    if right:
        b = Number(Number.Integer, 3)
    else:
        b = Number(Number.Float, 3.75)
    return combine(a, b)


@enum(i32)
class OptionalNumber:
    Present: i32
    Absent: None


def whole_enum_factory(T):
    if T is not OptionalNumber:
        return NotImplemented

    @inline
    def unwrap_or_default(value: T) -> i32:
        match value:
            case (OptionalNumber.Present, payload):
                return payload
            case OptionalNumber.Absent:
                return -1

    return unwrap_or_default


@compile
def exact_optional(value: OptionalNumber) -> i32:
    return 100


whole_enum = poly().append_template(whole_enum_factory)
exact_enum = poly().append_template(whole_enum_factory).append(exact_optional)


@compile
def run_whole_enum(present: i32) -> i32:
    value: OptionalNumber
    if present:
        value = OptionalNumber(OptionalNumber.Present, 7)
    else:
        value = OptionalNumber(OptionalNumber.Absent)
    return exact_enum(value) + whole_enum(value)


def bias_factory(T):
    bias = effect.poly_template_bias.amount

    @inline
    def add_bias(value: T) -> T:
        return value + bias

    return add_bias


add_bias = poly().append_template(bias_factory)

with effect(poly_template_bias=SimpleNamespace(amount=7), suffix='small_bias'):
    @compile
    def small_bias(value: i32) -> i32:
        return add_bias(value) + add_bias(value)


with effect(poly_template_bias=SimpleNamespace(amount=40), suffix='large_bias'):
    @compile
    def large_bias(value: i32) -> i32:
        return add_bias(value) + add_bias(value)


def twice(T):
    @compile(suffix=(T,))
    def twice(x: T) -> T:
        return x + x

    return twice


double = poly().append_template(twice)
double_as_float = poly().append_template(lambda T: twice(f64))


@meta.compile_factory
def subtract_factory(A, B):
    return meta.func(
        'subtract', [('left', A), ('right', B)], A,
        ast.parse('return left - A(right)').body, required_globals={'A': A},
    )


subtract = poly().append_template(subtract_factory)


@compile
def run_native(x: i32, y: f64) -> f64:
    return double(x) + twice(f64)(y) + subtract(y, x)


@compile
def run_widen(value: i32) -> f64:
    return double_as_float(value)


class PolyTemplateTest(DeferredTestCase):
    def assert_call_rejected(self, name, operation, argument_type, error, message):
        output = StringIO()
        with CompileSession(), redirect_stderr(output), self.assertRaisesRegex(error, message):
            @compile(suffix=name)
            def rejected(value: argument_type) -> i32:
                return operation(value)

            flush_all_pending_outputs()
        line = rejected.__wrapped__.__code__.co_firstlineno + 2
        self.assertIn(f'[test_poly_template.py:{line}:11]', output.getvalue())

    def test_scalar_literals_exact_override_and_single_evaluation(self):
        self.assertEqual(run_scalar(), 156.5)

    def test_arity_order_and_fallback(self):
        for which, expected in enumerate((1, 22, 13, 12, 32, 203)):
            with self.subTest(which=which):
                self.assertEqual(run_arity_dispatch(which), expected)

    def test_pointer_template_recursively_calls_the_same_poly(self):
        for depth in range(4):
            with self.subTest(depth=depth):
                self.assertEqual(run_pointer_forwarding(7, depth), 17)

    def test_base_overload_and_refinement_template_are_distinct(self):
        self.assertEqual(run_checked_dispatch(7), 124)

    def test_vector_lifts_the_same_operation_over_each_element(self):
        self.assertEqual(run_vectors(), 26.5)
        self.assertEqual(run_rows(), 29)

    def test_two_enums_mix_exact_and_template_payloads(self):
        for a, b, expected in ((1, 1, 23.0), (1, 0, 5.75),
                               (0, 1, 5.5), (0, 0, 6.25)):
            with self.subTest(a=a, b=b):
                self.assertEqual(run_enum(a, b), expected)

    def test_whole_enum_handled_before_payload_expansion(self):
        self.assertEqual(run_whole_enum(1), 107)
        self.assertEqual(run_whole_enum(0), 99)

    def test_same_argument_type_specializes_separately_per_effect(self):
        self.assertEqual(small_bias(3), 20)
        self.assertEqual(large_bias(3), 86)
        self.assertEqual(small_bias(4), 22)

    def test_codegen_and_python_factories_specialize_on_first_call(self):
        self.assertEqual(run_native(3, 4.5), 16.5)

    def test_bad_target_reports_types_at_the_original_call(self):
        op = poly().append_template(lambda T: None)
        self.assert_call_rejected('invalid_target', op, i64, TypeError,
                                  'poly template.*i64.*must return')

    def test_declined_static_call_and_factory_error_at_call_site(self):
        op = poly().append_template(lambda T: NotImplemented)
        self.assert_call_rejected('declined', op, i64, ValueError,
                                  r'no matching signature for \(i64\)')

        def broken(T):
            raise TypeError('factory cannot build this implementation')

        op = poly().append_template(unary_fallback).append_template(broken)
        self.assert_call_rejected('broken_factory', op, i64, TypeError,
                                  'factory cannot build this implementation')

    def test_enum_payload_coverage_and_return_diagnostics_at_call_site(self):
        def only_int(T):
            return inc_integer if T is i32 else NotImplemented

        op = poly().append_template(only_int)
        self.assert_call_rejected('partial_payloads', op, Number, ValueError,
                                  r"Variants \['Float'\]: \(f64\)")

        op = poly().append_template(inc_scalar)
        self.assert_call_rejected('different_payload_results', op, Number, ValueError,
                                  r'(?s)inconsistent return types.*return i32.*found f64')

        @inline
        def inferred_result(value):
            return value

        op = poly(inc_integer).append_template(
            lambda T: inferred_result if T is f64 else NotImplemented)
        self.assert_call_rejected('missing_payload_result', op, Number, TypeError,
                                  'requires a return annotation on inferred_result')

    def test_forwarded_calls_use_ordinary_argument_conversions(self):
        self.assertEqual(run_widen(7), 14.0)

        with CompileSession(), self.assertRaisesRegex(TypeError, 'Cannot implicitly convert'):
            @compile(suffix='invalid_conversion')
            def read_pointer(value: ptr[i32]) -> i32:
                return value[0]

            op = poly().append_template(lambda T: read_pointer)

            @compile(suffix='invalid_conversion')
            def from_float(value: f64) -> i32:
                return op(value)

            flush_all_pending_outputs()


if __name__ == '__main__':
    unittest.main()
