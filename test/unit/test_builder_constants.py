"""Builder constant operations use target precision and instruction semantics."""

from fractions import Fraction
import math
import unittest

from llvmlite import ir

from pythoc.builder.llvm_constants import constant_key, fold_instruction, storage_projection
from pythoc.builder.null_builder import CompileTimeOnlyError, NullBuilder
from pythoc.llvm_extensions import F128, constant


BYTE = ir.IntType(8)
WORD = ir.IntType(32)


class BuilderConstantsTest(unittest.TestCase):
    def test_integer_arithmetic(self):
        cases = (
            ('add', 255, 2, 1), ('sub', 0, 1, 255), ('mul', 64, 5, 64),
            ('and_', 6, 3, 2), ('or_', 6, 3, 7), ('xor', 6, 3, 5),
            ('shl', 9, 5, 32), ('ashr', -16, 2, 252), ('lshr', -16, 2, 60),
            ('sdiv', -7, 3, 254), ('srem', -7, 3, 255),
            ('udiv', 249, 3, 83), ('urem', 249, 4, 1),
        )
        for operation, left, right, expected in cases:
            with self.subTest(operation=operation):
                result = fold_instruction(operation, (ir.Constant(BYTE, left), ir.Constant(BYTE, right)))
                self.assertEqual(result.type, BYTE)
                self.assertEqual(result.constant, expected)

    def test_undefined_integer_operations_remain_runtime_operations(self):
        for operation, left, right in (
                ('sdiv', -128, -1), ('srem', -128, -1),
                ('udiv', 4, 0), ('urem', 4, 0),
                ('shl', 1, 8), ('ashr', 1, 255), ('lshr', 1, 8)):
            with self.subTest(operation=operation):
                self.assertIsNone(fold_instruction(
                    operation, (ir.Constant(BYTE, left), ir.Constant(BYTE, right))))

    def test_integer_casts_comparisons_and_unary(self):
        minus_one = ir.Constant(BYTE, 255)
        one = ir.Constant(BYTE, 1)
        for operation, operands, expected in (
                ('neg', (one,), 255), ('not_', (one,), 254),
                ('sext', (minus_one, WORD), (1 << 32) - 1),
                ('zext', (minus_one, WORD), 255),
                ('trunc', (ir.Constant(WORD, 0x123), BYTE), 0x23),
                ('icmp_signed', ('<', minus_one, one), 1),
                ('icmp_unsigned', ('<', minus_one, one), 0)):
            with self.subTest(operation=operation):
                self.assertEqual(fold_instruction(operation, operands).constant, expected)

    def test_float_arithmetic_and_non_finite_values(self):
        typ = ir.DoubleType()
        for operation, left, right, expected in (
                ('fadd', 2.5, 4, 6.5), ('fsub', 2.5, 4, -1.5),
                ('fmul', 2.5, -4, -10), ('fdiv', 2.5, -2, -1.25),
                ('fdiv', 1, -0.0, -math.inf), ('frem', -5.5, 2, -1.5),
                ('frem', 2.5, math.inf, 2.5)):
            with self.subTest(operation=operation, left=left, right=right):
                value = fold_instruction(operation, (constant(typ, left), constant(typ, right)))
                self.assertEqual(value.constant, expected)
        negative_zero = fold_instruction('frem', (constant(typ, -4), constant(typ, 2)))
        self.assertEqual(math.copysign(1, negative_zero.constant), -1)
        self.assertNotEqual(constant_key(negative_zero), constant_key(constant(typ, 0.0)))
        for operation, expected in (('fcmp_ordered', 0), ('fcmp_unordered', 1)):
            comparison = fold_instruction(operation, ('!=', constant(typ, math.nan), constant(typ, 0)))
            self.assertEqual(comparison.constant, expected)

    def test_wide_float_remainder_does_not_round_to_host_float(self):
        typ = F128.llvm_type
        left = constant(typ, 2 ** 100 + 3)
        right = constant(typ, 2 ** 100)
        result = fold_instruction('frem', (left, right))
        self.assertEqual(Fraction(*result.constant.as_integer_ratio()), 3)

    def test_aggregate_and_vector_paths(self):
        vector = ir.VectorType(BYTE, 2)
        vector_value = ir.Constant(vector, [1, 2])
        record = ir.LiteralStructType([WORD, ir.ArrayType(BYTE, 2)])
        empty = ir.Constant(record, None)
        one = ir.Constant(BYTE, 1)
        updated = fold_instruction('insert_value', (empty, one, (1, 1)))
        self.assertEqual(fold_instruction('extract_value', (updated, (1, 1))).constant, 1)
        self.assertEqual(fold_instruction('extract_value', (updated, (1, 0))).constant, 0)
        updated_vector = fold_instruction('insert_element', (vector_value, one, one))
        self.assertEqual(fold_instruction('extract_element', (updated_vector, one)).constant, 1)
        mask = ir.Constant(ir.VectorType(WORD, 2), [1, 0])
        shuffled = fold_instruction('shuffle_vector', (vector_value, updated_vector, mask))
        self.assertEqual([lane.constant for lane in shuffled.constant], [2, 1])

    def test_constant_identity_uses_bits_instead_of_literal_spelling(self):
        self.assertEqual(constant_key(ir.Constant(BYTE, -1)), constant_key(ir.Constant(BYTE, 255)))
        pair = ir.ArrayType(BYTE, 2)
        self.assertEqual(constant_key(ir.Constant(pair, None)),
                         constant_key(ir.Constant(pair, [0, 0])))
        self.assertEqual(constant_key(ir.Constant(pair, bytearray([1, 2]))),
                         constant_key(ir.Constant(pair, [1, 2])))

    def test_vector_operations_reuse_lane_rules(self):
        vector = ir.VectorType(BYTE, 2)
        left = ir.Constant(vector, [255, 12])
        right = ir.Constant(vector, [2, 4])
        quotient = fold_instruction('sdiv', (left, right))
        self.assertEqual([lane.constant for lane in quotient.constant], [0, 3])
        compared = fold_instruction('icmp_signed', ('<', left, right))
        self.assertEqual(compared.type, ir.VectorType(ir.IntType(1), 2))
        self.assertEqual([lane.constant for lane in compared.constant], [1, 0])

    def test_checked_integer_ops_and_pure_intrinsics(self):
        maximum = ir.Constant(BYTE, 127)
        one = ir.Constant(BYTE, 1)
        result = fold_instruction('sadd_with_overflow', (maximum, one))
        self.assertEqual([item.constant for item in result.constant], [128, 1])
        module = ir.Module()
        for name, value, expected in (
                ('ctpop', 0x55, 4), ('cttz', 0, 8), ('ctlz', 1, 7)):
            callee = ir.Function(module, ir.FunctionType(BYTE, [BYTE]), f'llvm.{name}.i8')
            folded = fold_instruction('call', (callee, [ir.Constant(BYTE, value)]))
            self.assertEqual(folded.constant, expected)
        opaque = ir.Function(module, ir.FunctionType(BYTE, [BYTE]), 'opaque')
        self.assertIsNone(fold_instruction('call', (opaque, [one])))

    def test_nonnumeric_extent_is_rejected_by_the_type_constructor(self):
        from pythoc import array, compile, i32

        @compile
        class Record:
            value: i32

        with self.assertRaisesRegex(TypeError, 'dimensions must be non-negative integers'):
            array[i32, Record(1)]

    def test_storage_projection_tracks_array_decay_and_rejects_cross_object_offsets(self):
        storage = ir.LiteralStructType([ir.ArrayType(WORD, 4), WORD])

        def offsets(*values):
            return [ir.Constant(WORD, value) for value in values]

        self.assertEqual(storage_projection(storage, (), offsets(0, 0, 0)), (0, 0))
        self.assertEqual(storage_projection(storage, (0, 0), offsets(3)), (0, 3))
        self.assertEqual(storage_projection(storage, (0, 3), offsets(-2)), (0, 1))
        self.assertIsNone(storage_projection(storage, (0, 3), offsets(1)))
        self.assertIsNone(storage_projection(storage, (1,), offsets(-1)))
        self.assertIsNone(storage_projection(storage, (), offsets(1)))

    def test_constexpr_builder_matches_recording_folds(self):
        constexpr = NullBuilder()
        left, right = ir.Constant(WORD, -21), ir.Constant(WORD, 2)
        self.assertEqual(constant_key(constexpr.sdiv(left, right)),
                         constant_key(fold_instruction('sdiv', (left, right))))
        with self.assertRaises(CompileTimeOnlyError):
            constexpr.sdiv(left, ir.Constant(WORD, 0))


if __name__ == '__main__':
    unittest.main()
