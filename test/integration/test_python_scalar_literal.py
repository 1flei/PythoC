"""Scalar results must round-trip without exposing an alternate Python type."""

import copy
import math
import operator
import unittest

from pythoc import (bool as pc_bool, compile, f32, f64, i8, i16, i32, i64,
                    i128, u8, u16, u32, u64)
from pythoc.builtin_entities import _scalar_payload
from pythoc.builtin_entities.pc_literal import pc_literal


def identity_for(ty):
    @compile(suffix=ty.get_name())
    def identity(value: ty) -> ty:
        return value

    return identity


IDENTITIES = {ty: identity_for(ty) for ty in (
    i8, i16, i32, i64, u8, u16, u32, u64, pc_bool, f32, f64, i128,
)}


class TestScalarLiteral(unittest.TestCase):
    def check(self, ty, value):
        identity = IDENTITIES[ty]
        result = identity(value)
        self.assertTrue(identity.is_fast_bound())
        for literal in (result, identity(result), identity(ty(value))):
            self.assertIs(type(literal), pc_literal)
            self.assertIs(literal._pc_type, ty)
            self.assertEqual(literal._value, value)
            self.assertEqual(literal._raw_value, value)
            self.assertEqual(repr(literal), repr(pc_literal(value, ty)))
            self.assertEqual(hash(literal), hash(ty(value)))
            self.assertIsNone(literal._fields)
            self.assertIsNone(literal._ctypes_owner)
            if _scalar_payload.HAS_INLINE and ty is not i128:
                self.assertFalse(hasattr(literal, '_state'))
        return result

    def test_pending_scalar_is_materialized_once(self):
        reads = []
        for ty in (i32, u64, f64, pc_bool, i128):
            def read():
                reads.append(ty)
                return ty(1)

            pending = pc_literal._from_pending_value(ty, read)
            for _ in range(2):
                self.assertEqual(IDENTITIES[ty](pending), 1)
            self.assertEqual(reads.count(ty), 1)

    def test_integer_boundaries_and_arithmetic(self):
        for ty, bits, signed in (
                (i8, 8, True), (i16, 16, True), (i32, 32, True), (i64, 64, True),
                (u8, 8, False), (u16, 16, False), (u32, 32, False), (u64, 64, False),
                (i128, 128, True)):
            with self.subTest(ty=ty):
                low = -(1 << (bits - 1)) if signed else 0
                high = (1 << (bits - signed)) - 1
                self.check(ty, low)
                result = self.check(ty, high)
                self.assertEqual(operator.index(result), high)
                self.assertEqual(result + 1, low)
                self.assertIs((result + 1)._pc_type, ty)

    def test_conversions_and_errors(self):
        yes = self.check(pc_bool, True)
        no = self.check(pc_bool, False)
        self.assertIs(yes._raw_value, True)
        self.assertFalse(no)
        self.assertEqual(IDENTITIES[i32](yes), 1)
        self.assertEqual(IDENTITIES[u64](yes), 1)
        self.assertEqual(IDENTITIES[f64](yes), 1.0)
        self.assertEqual(IDENTITIES[f64](IDENTITIES[u64](2**64 - 1)), float(2**64 - 1))
        for source, value, dest in ((i32, -1, u64), (u64, 2**63, i64),
                                    (i32, 256, u8), (i64, -2**40, i32)):
            with self.assertRaises(OverflowError):
                IDENTITIES[dest](IDENTITIES[source](value))
        with self.assertRaises(TypeError):
            IDENTITIES[i32](IDENTITIES[f32](1.25))

    def test_float_payload(self):
        for ty in (f32, f64):
            self.check(ty, 1.25)
            self.assertTrue(math.isnan(float(IDENTITIES[ty](float('nan')))))
            self.assertEqual(math.copysign(1, float(self.check(ty, -0.0))), -1)

    def test_copy_and_transition_to_richer_storage(self):
        a = self.check(i32, 42)
        b = copy.copy(a)
        self.assertIs(type(b), pc_literal)
        self.assertEqual(b, a)
        a._symbol_origin = object()
        self.assertEqual(int(a), 42)
        a._raw_value = 123
        self.assertEqual(IDENTITIES[i32](a), 123)
        self.assertEqual(int(b), 42)
        self.assertIsNone(b._symbol_origin)


if __name__ == '__main__':
    unittest.main()
