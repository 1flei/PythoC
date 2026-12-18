"""Implicit and explicit conversions, common types and constructors."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from pythoc import array, const, func, i32, i64, ptr, refined, void, volatile
from pythoc.builtin_entities.enum import _create_enum_type
from pythoc.builtin_entities.python_type import PythonType
from pythoc.builtin_entities.struct import create_struct_type
from pythoc.session import CompileSession
from pythoc.type_descriptor import can_convert, same_type
from pythoc.type_id import get_type_id
from pythoc.type_converter import TypeConverter


class TypeRelationsTest(unittest.TestCase):
    def setUp(self):
        from contextlib import ExitStack
        from pythoc.logger import logger

        contexts = ExitStack()
        self.addCleanup(contexts.close)
        contexts.enter_context(patch.object(logger, 'raise_on_error', True))
        contexts.enter_context(CompileSession())

    def test_native_callback_conversion_preserves_the_full_contract(self):
        from pythoc import u8
        from pythoc.artifact.native_abi import NativeABI

        signature = func[u8, u8]
        abi = NativeABI(parameters=((0, ('zeroext',), 0),))
        native = abi(signature)
        self.assertTrue(can_convert(native, abi(func['value': u8, u8])))
        for other in (signature, NativeABI()(signature),
                      NativeABI('win64cc', abi.parameters)(signature),
                      NativeABI(parameters=abi.parameters, result=('zeroext',))(signature)):
            with self.subTest(other=other):
                self.assertFalse(can_convert(native, other))
                self.assertFalse(can_convert(other, native, mode='explicit'))

    def test_enum_negative_field_index(self):
        choice = _create_enum_type([('Ok', i32, 0)], i32, node=None)
        with self.assertRaisesRegex(IndexError, 'out of range'):
            choice.get_field_type(-1)

    def test_pointee_qualifiers_are_directional(self):
        self.assertTrue(can_convert(ptr[i32], ptr[const[i32]]))
        self.assertFalse(can_convert(ptr[const[i32]], ptr[i32]))
        self.assertFalse(can_convert(ptr[volatile[i32]], ptr[i32]))
        self.assertTrue(can_convert(ptr[const[i32]], ptr[i32], mode='explicit'))

    def test_refinement_requires_constraint_proof_through_qualifier(self):
        positive = refined[i32, 'positive']
        negative = refined[i32, 'negative']
        self.assertFalse(can_convert(i32, const[positive]))
        self.assertFalse(can_convert(positive, negative))
        self.assertFalse(can_convert(const[positive], const[negative], mode='explicit'))
        self.assertTrue(can_convert(positive, i32))
        self.assertTrue(can_convert(positive, const[positive]))

    def test_unapplied_func_constructor_is_not_a_data_pointer_type(self):
        self.assertFalse(same_type(func, ptr[void]))
        self.assertNotEqual(get_type_id(func), get_type_id(ptr[void]))
        self.assertFalse(can_convert(func, ptr[void]))
        with self.assertRaisesRegex(TypeError, 'specialized func'):
            func.get_llvm_type()

    def test_callable_wrapper_admission_checks_signature(self):
        callable_type = func[i32, i32]
        wrapper = SimpleNamespace(
            _is_compiled=True,
            _func_info=SimpleNamespace(callable_pc_type=callable_type),
        )
        source = PythonType.wrap(wrapper)
        self.assertTrue(can_convert(source, callable_type))
        self.assertFalse(can_convert(source, func[i64, i64]))

    def test_ternary_pointer_common_type_keeps_qualifiers(self):
        self.assertTrue(same_type(
            TypeConverter.infer_unified_pc_type(ptr[const[i32]], ptr[i32]),
            ptr[const[i32]]))
        self.assertTrue(same_type(
            TypeConverter.infer_unified_pc_type(ptr[i32], ptr[const[i32]]),
            ptr[const[i32]]))

    def test_numeric_common_type_is_symmetric_and_backend_independent(self):
        from pythoc import i8, u8, u32, u64, f32, f64
        from pythoc.type_descriptor import common_numeric_type
        cases = [(i32, u32, u32), (i64, u32, i64), (i32, u64, u64),
                 (i8, u8, u8), (const[i32], refined[i32, 'positive'], i32),
                 (f32, f64, f64), (f32, i64, f32)]
        for left, right, expected in cases:
            with self.subTest(left=left, right=right):
                with patch.object(i32, 'get_llvm_type',
                                  side_effect=AssertionError('backend called')):
                    self.assertTrue(same_type(common_numeric_type(left, right), expected))
                    self.assertTrue(same_type(common_numeric_type(right, left), expected))
                    self.assertTrue(same_type(
                        TypeConverter.infer_unified_pc_type(left, right), expected))
        self.assertIsNone(common_numeric_type(ptr[i32], f64))

    def test_pointer_comparison_uses_semantic_pointees(self):
        from pythoc.type_descriptor import can_compare_pointers
        self.assertTrue(can_compare_pointers(ptr[const[i32]], ptr[volatile[i32]]))
        self.assertFalse(can_compare_pointers(ptr[refined[i32, 'checked']], ptr[i32]))
        with patch.object(i32, 'get_llvm_type',
                          side_effect=AssertionError('backend called')):
            self.assertTrue(can_compare_pointers(ptr[i32], ptr[i32]))

    def test_void_pointer_qualifiers_and_common_selection_share_relations(self):
        from pythoc.type_descriptor import common_value_type, can_subtract_pointers
        from pythoc import volatile
        combined = ptr[volatile[const[i32]]]
        for source in (ptr[const[i32]], const[array[i32, 2]]):
            self.assertTrue(can_convert(source, ptr[const[void]]))
            self.assertFalse(can_convert(source, ptr[void]))
        self.assertFalse(can_convert(ptr[const[void]], ptr[i32]))
        with patch.object(i32, 'get_llvm_type', side_effect=AssertionError('backend called')):
            for left, right in ((ptr[const[i32]], ptr[volatile[i32]]),
                                (ptr[const[void]], ptr[volatile[i32]])):
                self.assertTrue(same_type(common_value_type(left, right), combined))
                self.assertTrue(same_type(common_value_type(right, left), combined))
            self.assertTrue(can_subtract_pointers(ptr[const[i32]], ptr[volatile[i32]]))
            self.assertFalse(can_subtract_pointers(ptr[i32], ptr[i64]))
            self.assertFalse(can_subtract_pointers(ptr[i32], ptr[void]))
        self.assertFalse(can_convert(func[i32, i32], ptr[i32]))
        self.assertTrue(can_convert(func[i32, i32], ptr[void]))
        self.assertTrue(can_convert(func[i32, i32], ptr[i32], mode='explicit'))

    def test_refinement_erasure_composes_with_underlying_conversion(self):
        checked = refined[i32, 'checked']
        self.assertTrue(can_convert(checked, i64))
        self.assertTrue(can_convert(checked, i64, mode='explicit'))
        self.assertFalse(can_convert(checked, refined[i64, 'checked']))
        self.assertFalse(can_convert(i64, checked))

    def test_compatibility_alias_uses_authoritative_direction(self):
        from pythoc import i24, struct
        self.assertEqual(i32.is_compatible_with(i24), can_convert(i32, i24))
        left, right = struct[i32], struct[ptr[i32]]
        left._structure_hash = right._structure_hash = 0
        self.assertFalse(left.is_compatible_with(right))
        self.assertEqual(left.is_compatible_with(right), can_convert(left, right))

    def test_integer_index_and_varargs_categories_use_type_metadata(self):
        from pythoc import i8, u1, u8, u16, f32, f64, bool as pc_bool
        from pythoc.type_descriptor import is_integer_operand, default_argument_promotion
        for source in (i8, u1, u8, const[u16], pc_bool, refined[i32, 'checked']):
            self.assertTrue(is_integer_operand(source))
        self.assertFalse(is_integer_operand(f64))
        self.assertFalse(is_integer_operand(PythonType.wrap(1.5)))
        for source in (i8, u1, u8, const[u16], pc_bool):
            self.assertIs(default_argument_promotion(source), i32)
        self.assertIs(default_argument_promotion(const[f32]), f64)
        self.assertIsNone(default_argument_promotion(i64))

    def test_array_and_simd_reject_boolean_extents_and_proof_lanes(self):
        from pythoc import simd
        with self.assertRaises(TypeError):
            array[i32, True]
        with self.assertRaises(TypeError):
            simd[i32, True]
        with self.assertRaises(TypeError):
            simd[refined[i32, 'checked'], 4]

    def test_array_decay_preserves_pointee_storage_qualifiers(self):
        from pythoc.type_descriptor import array_decay_type
        source = const[array[i32, 3]]
        self.assertTrue(same_type(array_decay_type(source), ptr[const[i32]]))
        self.assertFalse(can_convert(source, ptr[i32]))
        self.assertTrue(can_convert(source, ptr[const[i32]]))
        self.assertTrue(same_type(array_decay_type(volatile[array[i32, 2, 3]]),
                                  ptr[volatile[array[i32, 3]]]))

    def test_qualified_array_alias_decays_to_a_qualified_pointee(self):
        from pythoc.type_resolver import TypeReference

        with CompileSession():
            row = TypeReference('Row', {'Row': array[i32, 3]})
            self.assertTrue(can_convert(row, ptr[i32]))
            source = const[row]
            self.assertTrue(can_convert(source, ptr[const[i32]]))
            self.assertFalse(can_convert(source, ptr[i32]))

    def test_selection_preserves_refinement_while_arithmetic_forgets_it(self):
        from pythoc.type_descriptor import common_numeric_type
        checked = refined[i32, 'checked']
        self.assertTrue(same_type(TypeConverter.infer_unified_pc_type(checked, checked), checked))
        self.assertTrue(same_type(TypeConverter.infer_unified_pc_type(const[checked], checked), checked))
        self.assertIs(common_numeric_type(checked, checked), i32)

    def test_selection_preserves_weaker_existing_proof_in_both_orders(self):
        from pythoc.type_descriptor import common_numeric_type, common_value_type
        weaker = refined[i32, 'checked']
        stronger = refined[i32, 'checked', 'extra']
        equivalent = refined[i32, 'extra', 'checked']
        unrelated = refined[i32, 'unrelated']
        for left, right in ((weaker, stronger), (stronger, weaker)):
            with self.subTest(left=left, right=right):
                self.assertTrue(same_type(common_value_type(left, right), weaker))
                self.assertTrue(same_type(common_numeric_type(left, right), i32))
        self.assertTrue(same_type(common_value_type(stronger, equivalent),
                                  common_value_type(equivalent, stronger)))
        self.assertTrue(same_type(common_value_type(weaker, unrelated), i32))

    def test_anonymous_unions_do_not_inherit_record_field_conversions(self):
        from pythoc import struct, u32, union
        source = union['value': i32]
        identical = union['value': i32]
        different = union['value': u32]
        record = struct['value': i32]
        self.assertTrue(can_convert(source, identical))
        for first, second in ((source, different), (different, source),
                              (source, record), (record, source)):
            for mode in ('implicit', 'explicit'):
                with self.subTest(source=first, target=second, mode=mode):
                    self.assertFalse(can_convert(first, second, mode=mode))

    def test_constructor_labels_dimensions_and_type_arguments_are_checked(self):
        from pythoc import struct, union, simd
        invalid = (lambda: struct['same': i32, 'same': i64],
                   lambda: union['same': i32, 'same': i64],
                   lambda: func['same': i32, 'same': i64, i32],
                   lambda: func[i32, 'result': i32],
                   lambda: ptr[i32, -1], lambda: ptr[i32, True],
                   lambda: array['element': i32, 3], lambda: array[int, 3],
                   lambda: ptr[int], lambda: const[int], lambda: const[i32, i64],
                   lambda: const['named': i32], lambda: refined[int, 'tag'],
                   lambda: refined[void, 'tag'], lambda: refined['named': i32, 'tag'],
                   lambda: create_struct_type([void]), lambda: func[void, i32],
                   lambda: simd['element': i32, 4])
        for constructor in invalid:
            with self.assertRaises(TypeError):
                constructor()
        self.assertTrue(same_type(ptr[i32, None, 3], ptr[array[i32, 3]]))
        self.assertTrue(same_type(func[None], func[void]))

    def test_enum_tags_are_representable_and_payload_discriminants_unique(self):
        from pythoc import i8, f64
        with self.assertRaisesRegex(TypeError, 'not representable'):
            _create_enum_type([('Overflow', None, 128)], i8, node=None)
        with self.assertRaisesRegex(TypeError, 'distinct tag values'):
            _create_enum_type([('First', i32, 0), ('Second', f64, 0)], i32, node=None)
        with self.assertRaisesRegex(TypeError, 'enum tag type must be an integer'):
            _create_enum_type([('Value', None, 0)], f64, node=None)
        aliases = _create_enum_type([('First', None, 0), ('Alias', None, 0)], i32, node=None)
        self.assertEqual(aliases.First, aliases.Alias)
        self.assertTrue(same_type(_create_enum_type([('Empty', None, 0)], i32, node=None),
                                  _create_enum_type([('Empty', void, 0)], i32, node=None)))

    def test_value_dependent_constructors_and_array_decay(self):
        result = _create_enum_type([('Ok', i32, 0), ('Empty', None, 1)], i32, node=None)
        tagged = create_struct_type([PythonType.wrap(0), i64],
                                    ['tag', 'payload'])
        wrong_tag = create_struct_type([PythonType.wrap(9), i64],
                                       ['tag', 'payload'])
        self.assertTrue(can_convert(tagged, result))
        self.assertFalse(can_convert(wrong_tag, result))
        self.assertTrue(can_convert(PythonType.wrap((0, 4)), result))
        self.assertFalse(can_convert(PythonType.wrap((1, 4)), result))
        self.assertFalse(can_convert(PythonType.wrap((9,)), result))
        self.assertTrue(can_convert(array[i32, 3], ptr[i32]))
        self.assertTrue(can_convert(array[i32, 2, 3], ptr[array[i32, 3]]))
        self.assertFalse(can_convert(array[i32, 3], ptr[i64]))
        self.assertTrue(can_convert(PythonType.wrap([1, 2]), array[i32, 2]))
        self.assertFalse(can_convert(PythonType.wrap([1, 2, 3]), array[i32, 2]))

    def test_backend_cast_categories_do_not_authorize_type_conversion(self):
        from pythoc import f32, void
        self.assertFalse(can_convert(ptr[i32], f32, mode='explicit'))
        self.assertFalse(can_convert(f32, ptr[i32], mode='explicit'))
        self.assertFalse(can_convert(i32, ptr[i32], mode='implicit'))
        self.assertTrue(can_convert(i32, ptr[i32], mode='explicit'))
        self.assertTrue(can_convert(PythonType.wrap('hello'), ptr[void]))

    def test_string_literal_adapts_to_signed_and_unsigned_c_char(self):
        from pythoc import bool as pc_bool, i8, u8

        literal = PythonType.wrap('hello')
        for byte in (i8, u8):
            for pointee in (byte, const[byte], volatile[byte]):
                with self.subTest(pointee=pointee):
                    self.assertTrue(can_convert(literal, ptr[pointee]))
            other = u8 if byte is i8 else i8
            self.assertFalse(can_convert(ptr[byte], ptr[other]))
            self.assertFalse(can_convert(array[byte, 4], ptr[other]))
        for pointee in (pc_bool, i32, refined[u8, 'checked']):
            with self.subTest(pointee=pointee):
                self.assertFalse(can_convert(literal, ptr[pointee]))
