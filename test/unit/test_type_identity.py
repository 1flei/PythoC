"""Structural type identity, canonical graphs and specialization keys."""

import unittest
from unittest.mock import patch

from pythoc import array, const, func, i32, i64, ptr, refined, void, volatile
from pythoc.builtin_entities.enum import _create_enum_type
from pythoc.builtin_entities.python_type import PythonType
from pythoc.builtin_entities.struct import create_struct_type
from pythoc.session import CompileSession
from pythoc.type_descriptor import RegistrationTypeCache, can_convert, same_type, type_key
from pythoc.type_graph import validate_type_graph
from pythoc.type_id import get_type_id
from pythoc.type_converter import ImplicitCoercer
from pythoc.utils.naming import normalize_suffix


class TypeIdentityTest(unittest.TestCase):
    def setUp(self):
        from contextlib import ExitStack
        from pythoc.logger import logger

        contexts = ExitStack()
        self.addCleanup(contexts.close)
        contexts.enter_context(patch.object(logger, 'raise_on_error', True))
        contexts.enter_context(CompileSession())

    def test_extended_floats_share_the_builtin_scalar_home(self):
        from pythoc import f16, bf16, f32, f64, f128
        from pythoc.builtin_entities import types
        for scalar in (f16, bf16, f32, f64, f128):
            self.assertIs(getattr(types, scalar.__name__), scalar)
            self.assertEqual(scalar.__module__, types.__name__)

    def test_declared_scalar_identity_propagates_through_type_graphs(self):
        def scalar(version):
            class Scalar(i32):
                @classmethod
                def __pc_identity__(cls):
                    return ('vendor', 'word', version)

            return Scalar

        a, b, other = scalar(1), scalar(1), scalar(2)
        self.assertIsNot(a, b)
        self.assertFalse(same_type(a, i32))
        self.assertFalse(same_type(a, scalar(True)))

        def types(t):
            return (t, ptr[t], array[t, 3], func[ptr[t], t],
                    create_struct_type([i32, ptr[t]], ['tag', 'data']))

        for left, right, changed in zip(types(a), types(b), types(other)):
            self.assertTrue(same_type(left, right))
            self.assertEqual(get_type_id(left), get_type_id(right))
            self.assertEqual(normalize_suffix(left), normalize_suffix(right))
            self.assertFalse(same_type(left, changed))
            self.assertNotEqual(get_type_id(left), get_type_id(changed))

    def test_scalar_identity_is_declared_on_the_exact_class(self):
        class Parent(i32):
            @classmethod
            def __pc_identity__(cls):
                return ('vendor', 'word', 1)

        class Derived(Parent):
            pass

        self.assertFalse(same_type(Parent, Derived))
        self.assertNotEqual(get_type_id(Parent), get_type_id(Derived))

    def test_invalid_scalar_identity_is_rejected(self):
        class InstanceMethod(i32):
            def __pc_identity__(self):
                return 'instance'

        class Unstable(i32):
            @classmethod
            def __pc_identity__(cls):
                return ('vendor', object())

        class Broken(i32):
            @classmethod
            def __pc_identity__(cls):
                raise ValueError('invalid version')

        for scalar, reason in ((InstanceMethod, 'classmethod'),
                               (Unstable, 'stable type identity'),
                               (Broken, 'invalid version')):
            with self.subTest(scalar=scalar):
                with self.assertRaisesRegex(TypeError, '__pc_identity__.*' + reason):
                    get_type_id(ptr[scalar])

    def test_registration_reads_shared_children_once(self):
        from pythoc import type_graph

        shared = ptr[i32]
        signature = func[shared, ptr[shared], i32]
        cache = RegistrationTypeCache()
        with patch.object(type_graph, '_shape', wraps=type_graph._shape) as shape:
            cache.intern(shared)
            cache.intern(ptr[shared])
            key = cache.key(signature)
        self.assertEqual(sum(call.args[0] is shared for call in shape.call_args_list), 1)
        self.assertEqual(key, type_key(signature))

    def test_registration_preserves_order_and_mutations(self):
        mutable = type('Mutable', (ptr,), {
            '_pc_specialized': True, 'pointee_type': i32,
        })
        signature = func[ptr[i32], i64]

        def graph(*inputs):
            cache = RegistrationTypeCache()
            for item in inputs:
                cache.reference(item)
            return cache.key(signature)

        first = graph(mutable, i64, ptr[i32])
        self.assertEqual(first, graph(ptr[i32], i64, mutable))
        self.assertNotEqual(first, graph(i64, mutable, ptr[i32]))
        self.assertNotEqual(first, graph(mutable, i64))
        # The registration root is the only new node for existing types.
        self.assertEqual(len(first[1]), len(type_key(signature)[1]) + 1)
        mutable.pointee_type = i64
        self.assertNotEqual(first, graph(mutable, i64, ptr[i32]))

    def test_long_id_iff_exact_type_for_representative_constructors(self):
        types = (i32, i64, const[i32], volatile[i32], ptr[i32],
                 ptr[const[i32]], ptr[volatile[i32]],
                 refined[i32, 'checked'], PythonType.wrap(1),
                 PythonType.wrap(True), PythonType.wrap('1'))
        for left in types:
            for right in types:
                with self.subTest(left=left, right=right):
                    self.assertEqual(get_type_id(left) == get_type_id(right),
                                     same_type(left, right))
        self.assertEqual(get_type_id(const[i32]), const[i32].get_type_id())
        self.assertNotEqual(get_type_id(PythonType.wrap(1)),
                            get_type_id(PythonType.wrap(True)))
        self.assertNotEqual(get_type_id(PythonType.wrap(float('nan'))),
                            get_type_id(PythonType.wrap(float('nan'))))

    def test_same_display_name_is_not_pointer_compatibility(self):
        left = create_struct_type([i32], ['value'],
                                  python_class=type('SameName', (), {}))
        right = create_struct_type([i64], ['value'],
                                   python_class=type('SameName', (), {}))
        self.assertEqual(left.get_name(), right.get_name())
        self.assertFalse(same_type(left, right))
        self.assertFalse(ImplicitCoercer.are_compatible_pointers(ptr[left], ptr[right]))
        self.assertTrue(can_convert(ptr[left], ptr[right], mode='explicit'))

    def test_named_record_copies_keep_the_source_type(self):
        first = create_struct_type([i32], ['x'], python_class=type('First', (), {}))
        second = create_struct_type([i32], ['x'], python_class=type('Second', (), {}))
        fields = create_struct_type([i32])
        self.assertTrue(can_convert(first, const[first]))
        self.assertTrue(can_convert(fields, first))
        self.assertFalse(can_convert(first, second))
        self.assertFalse(can_convert(first, fields))
        self.assertFalse(can_convert(create_struct_type([first]), create_struct_type([second])))
        self.assertTrue(can_convert(first, second, mode='explicit'))

    def test_type_recognition_does_not_probe_arbitrary_attribute_protocols(self):
        from pythoc.type_descriptor import specialization_key
        from pythoc import effect
        namespace = effect
        self.assertEqual(specialization_key(namespace), specialization_key(namespace))
        self.assertNotEqual(specialization_key(namespace)[0], 'pc-type')

    def test_function_names_are_identity_but_not_conversion(self):
        named = func['value': i32, i32]
        unnamed = func[i32, i32]
        self.assertFalse(same_type(named, unnamed))
        self.assertTrue(can_convert(named, unnamed))
        self.assertFalse(can_convert(func[i64, i32], unnamed))

    def test_cyclic_pyconst_identity_is_finite_and_distinct(self):
        first, second = [], []
        first.append(first)
        second.append(second)
        left = PythonType.wrap(first, is_constant=True)
        right = PythonType.wrap(second, is_constant=True)
        self.assertEqual(get_type_id(left), get_type_id(left))
        self.assertFalse(same_type(left, right))
        self.assertNotEqual(get_type_id(left), get_type_id(right))

    def test_structural_heads_use_the_same_exact_values_as_ids(self):
        malformed = type('BooleanExtent', (array,),
                         dict(element_type=i32, dimensions=(True,)))
        regular = array[i32, 1]
        self.assertNotEqual(get_type_id(malformed), get_type_id(regular))
        self.assertFalse(same_type(malformed, regular))

    def test_nested_specialization_keys_share_type_identity(self):
        from pythoc.type_descriptor import specialization_key
        from pythoc.meta.normalize import normalize_factory_key
        first, second = {'value': [ptr[i32]]}, {'value': [ptr[i32]]}
        self.assertEqual(specialization_key(first), specialization_key(second))
        self.assertEqual(normalize_suffix(first).identity, specialization_key(first))
        self.assertEqual(normalize_factory_key(first), normalize_factory_key(second))
        self.assertNotEqual(specialization_key(first), specialization_key({'value': [ptr[i64]]}))

    def test_cyclic_specialization_identity_is_finite_but_factory_is_rejected(self):
        from pythoc.type_descriptor import specialization_key
        from pythoc.meta.normalize import normalize_factory_key
        cycle = []
        cycle.append(cycle)
        self.assertEqual(normalize_suffix(cycle).identity, specialization_key(cycle))
        with self.assertRaisesRegex(TypeError, 'cyclic factory input'):
            normalize_factory_key(cycle)

    def test_standard_predicate_identity_uses_family_and_current_type_arguments(self):
        from pythoc.std.refinement import nonnull, positive, nonnegative, in_range
        first = nonnull(ptr[i32])
        second = nonnull(ptr[i32])
        self.assertTrue(same_type(first, second))
        self.assertEqual(get_type_id(first), get_type_id(second))
        self.assertTrue(can_convert(first, second))
        self.assertTrue(can_convert(second, first))
        self.assertFalse(same_type(first, nonnull(ptr[i64])))
        self.assertFalse(same_type(positive(i32), nonnegative(i32)))
        self.assertTrue(same_type(in_range(i32, 0, 10), in_range(i32, 0, 10)))
        self.assertFalse(can_convert(in_range(i32, 0, 10), in_range(i32, 1, 10)))
        self.assertNotEqual(get_type_id(refined[i32, lambda value: value > 0]),
                            get_type_id(refined[i32, lambda value: value > 0]))
        self.assertNotEqual(get_type_id(refined), get_type_id(ptr[void]))

    def test_recursion_unrolling_has_one_key(self):
        node = create_struct_type([], ['next', 'value'],
                                  python_class=type('Node', (), {}))
        quoted = ptr[ptr['Node']]
        concrete = ptr[ptr[node]]
        from pythoc.forward_ref import mark_type_defined
        mark_type_defined('Node', node)
        node._field_types = [quoted, i32]
        self.assertEqual(type_key(quoted), type_key(concrete))
        self.assertEqual(get_type_id(quoted), get_type_id(concrete))

    def test_incomplete_declaration_has_provisional_identity(self):
        record = create_struct_type([], ['value'],
                                    python_class=type('Pending', (), {}))
        record._field_types = [None]
        before = get_type_id(ptr[record])
        with self.assertRaisesRegex(TypeError, 'Incomplete PythoC value type'):
            validate_type_graph(record)
        record._field_types = [i32]
        self.assertNotEqual(before, get_type_id(ptr[record]))

    def test_anonymous_record_identity_uses_resolved_field_types(self):
        from pythoc import struct
        from pythoc.forward_ref import mark_type_defined

        forward = struct['member': ptr['AnonymousRecordFieldAlias']]
        mark_type_defined('AnonymousRecordFieldAlias', i32)
        complete = struct['member': ptr[i32]]
        self.assertTrue(same_type(forward, complete))
        self.assertEqual(get_type_id(forward), get_type_id(complete))

    def test_incomplete_same_name_declarations_remain_distinct(self):
        first = create_struct_type([], ['value'],
                                   python_class=type('Pending', (), {}))
        second = create_struct_type([], ['value'],
                                    python_class=type('Pending', (), {}))
        first._field_types = [None]
        second._field_types = [None]
        self.assertFalse(same_type(first, second))
        self.assertNotEqual(get_type_id(first), get_type_id(second))

    def test_identity_does_not_query_backend(self):
        with patch.object(i32, 'get_llvm_type',
                          side_effect=AssertionError('backend called')):
            self.assertTrue(same_type(ptr[i32], ptr[i32]))
            self.assertTrue(can_convert(ptr[i32], ptr[const[i32]]))

    def test_normalized_suffix_retains_type_identity(self):
        small = normalize_suffix((ptr[i32],))
        large = normalize_suffix((ptr[i64],))
        self.assertNotEqual(small.identity, large.identity)
        self.assertIs(normalize_suffix(small), small)

    def test_full_id_tracks_additional_composites(self):
        result = _create_enum_type([('Ok', i32, 0), ('Err', i64, 1)], i32, node=None)
        near = _create_enum_type([('Ok', i32, 0), ('Err', i64, 2)], i32, node=None)
        types = (array[i32, 3], array[i32, 4], func[i32, i64],
                 func['x': i32, i64], result, near,
                 create_struct_type([i32, i64], ['x', 'y']),
                 create_struct_type([i32, i64], ['x', 'z']))
        for left in types:
            for right in types:
                with self.subTest(left=left, right=right):
                    self.assertEqual(get_type_id(left) == get_type_id(right),
                                     same_type(left, right))
