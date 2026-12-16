"""Storage rules, type completion and recursive graph validation."""

import unittest
from unittest.mock import patch

from llvmlite import ir

from pythoc import array, const, func, i32, i64, ptr, refined, void, volatile
from pythoc.builtin_entities.python_type import PythonType
from pythoc.builtin_entities.struct import create_struct_type
from pythoc.session import CompileSession
from pythoc.type_descriptor import can_convert, same_type
from pythoc.type_graph import validate_type_graph
from pythoc.type_id import get_type_id
from pythoc.valueref import wrap_value


class TypeStorageTest(unittest.TestCase):
    def setUp(self):
        from contextlib import ExitStack
        from pythoc.logger import logger

        contexts = ExitStack()
        self.addCleanup(contexts.close)
        contexts.enter_context(patch.object(logger, 'raise_on_error', True))
        contexts.enter_context(CompileSession())

    def test_implicit_zero_fill_cannot_forge_proofs(self):
        from pythoc import linear, struct
        from pythoc.type_descriptor import can_zero_initialize
        checked = refined[i32, 'checked']
        self.assertTrue(can_zero_initialize(array[i32, 2]))
        self.assertFalse(can_zero_initialize(array[checked, 2]))
        self.assertFalse(can_zero_initialize(struct[linear]))
        self.assertFalse(can_convert(PythonType.wrap([]), array[checked, 1]))
        self.assertFalse(can_convert(PythonType.wrap(()), struct[checked]))
        self.assertFalse(can_convert(PythonType.wrap(0), struct[checked]))
        self.assertTrue(can_convert(PythonType.wrap([]), array[i32, 1]))

    def test_qualifier_resolution_rejects_an_alias_to_itself(self):
        from pythoc.type_resolver import TypeReference

        with CompileSession():
            namespace = {}
            alias = const[TypeReference('Cycle', namespace)]
            namespace['Cycle'] = alias
            with self.assertRaisesRegex(TypeError, 'Cyclic type qualifier'):
                can_convert(alias, i32)

    def test_atomic_admission_preserves_storage_and_refinement_rules(self):
        from pythoc import i24, f64
        from pythoc.type_descriptor import atomic_value_is_supported
        self.assertTrue(atomic_value_is_supported(i32, 'add'))
        self.assertTrue(atomic_value_is_supported(const[i32], 'load'))
        self.assertFalse(atomic_value_is_supported(const[i32], 'store'))
        self.assertFalse(atomic_value_is_supported(i24, 'load'))
        self.assertFalse(atomic_value_is_supported(f64, 'load'))
        checked = refined[i32, 'checked']
        self.assertTrue(atomic_value_is_supported(checked, 'store'))
        self.assertFalse(atomic_value_is_supported(checked, 'add'))
        self.assertTrue(atomic_value_is_supported(ptr[i32], 'xchg'))
        self.assertFalse(atomic_value_is_supported(ptr[i32], 'add'))

    def test_ordinary_cast_cannot_erase_linear_storage_or_carriers(self):
        from pythoc import linear, struct
        from pythoc.type_descriptor import contains_linear_storage
        token = wrap_value(ir.Constant(linear.get_llvm_type(), []),
                           kind='value', type_hint=linear)
        carrier = PythonType.wrap([token])
        self.assertTrue(contains_linear_storage(struct[linear]))
        self.assertFalse(contains_linear_storage(ptr[linear]))
        self.assertFalse(can_convert(linear, void, mode='explicit'))
        self.assertFalse(can_convert(carrier, void, mode='explicit'))
        for mode in ('implicit', 'explicit'):
            self.assertFalse(can_convert(linear, PythonType.wrap([], is_constant=True),
                                         mode=mode, value=token))
        self.assertFalse(can_convert(struct[linear], struct[i32]))
        cycle = [token]
        cycle.append(cycle)
        self.assertTrue(contains_linear_storage(PythonType.wrap(cycle)))

    def test_storage_qualifiers_survive_refinement_in_both_nesting_orders(self):
        from pythoc import struct, static
        from pythoc.ir_helpers import is_const, is_volatile, is_static
        from pythoc.type_descriptor import array_decay_type, contains_const_storage
        inside = refined[const[i32], 'inside_const']
        self.assertTrue(is_const(inside))
        from pythoc.forward_ref import mark_type_defined
        from pythoc.builtin_entities.refined import _create_refined_type_class
        mark_type_defined('ReadonlyStorageAlias', const[i32])
        quoted = _create_refined_type_class('ReadonlyStorageAlias', [], ['quoted_storage'], node=None)
        self.assertTrue(is_const(quoted))
        mixed = volatile[refined[static[const[i32]], 'mixed_storage']]
        self.assertTrue(is_const(mixed))
        self.assertTrue(is_volatile(mixed))
        self.assertTrue(is_static(mixed))
        record = struct['fixed': const[i32], 'mutable': i32]
        self.assertFalse(is_const(record))
        self.assertTrue(contains_const_storage(record))
        self.assertFalse(contains_const_storage(ptr[record]))
        array_proof = refined[const[array[i32, 2]], 'array_checked']
        self.assertTrue(same_type(array_decay_type(array_proof), ptr[const[i32]]))

    def test_zero_initialization_resolves_quoted_storage_types(self):
        from pythoc.forward_ref import mark_type_defined
        from pythoc.type_descriptor import can_zero_initialize
        ordinary = create_struct_type([i32], ['value'])
        proof = create_struct_type([refined[i32, 'quoted_checked']], ['value'])
        mark_type_defined('ZeroOrdinary', ordinary)
        mark_type_defined('ZeroProof', proof)
        self.assertTrue(can_zero_initialize('ZeroOrdinary'))
        self.assertFalse(can_zero_initialize('ZeroProof'))
        self.assertFalse(can_zero_initialize('ZeroUnknown'))

    def test_storage_checks_follow_values_and_stop_at_pointer_edges(self):
        from pythoc import linear
        from pythoc.logger import logger
        from pythoc.type_descriptor import (
            contains_linear_storage, contains_refinement_storage,
            validate_static_storage,
        )
        checked = refined[i32, 'checked']
        record = create_struct_type([checked], ['value'])
        self.assertTrue(contains_refinement_storage(const[record]))
        self.assertFalse(contains_refinement_storage(ptr[record]))
        self.assertFalse(contains_refinement_storage(func[checked, i32]))
        self.assertTrue(contains_linear_storage(create_struct_type([linear], ['token'])))
        self.assertFalse(contains_linear_storage(ptr[linear]))
        with patch.object(logger, 'raise_on_error', True):
            with self.assertRaisesRegex(TypeError, 'zero-initialize'):
                validate_static_storage(record, None, zero_initialized=True)
            with self.assertRaisesRegex(TypeError, 'linear'):
                validate_static_storage(linear, None)
        validate_static_storage(ptr[record], None, zero_initialized=True)

    def test_resolved_refinement_exposes_its_authoritative_predicate(self):
        from pythoc.forward_ref import mark_type_defined
        from pythoc.std.refinement import nonnull
        from pythoc.type_resolver import TypeResolver

        proof = nonnull(ptr['PredicateMethodTarget'])
        mark_type_defined('PredicateMethodTarget', i64)
        resolved = TypeResolver.resolve_type(proof, required=True)
        self.assertIs(resolved.predicate, proof.predicate)
        self.assertTrue(same_type(resolved._base_type, ptr[i64]))

    def test_preparation_reuses_closed_subgraphs_and_rechecks_opaque_edges(self):
        from pythoc import struct
        from pythoc.type_graph import prepare_type
        from pythoc.type_resolver import TypeReference

        with CompileSession() as session:
            namespace = {}
            resolved = struct['data': array[i32, 3]]
            pending = ptr[TypeReference('LatePointee', namespace)]
            root = struct['resolved': resolved, 'pending': pending]
            prepare_type(root)
            self.assertIn(resolved, session.type_graph.prepared_types)
            self.assertNotIn(root, session.type_graph.prepared_types)
            namespace['LatePointee'] = i64
            prepare_type(root)
            self.assertIn(root, session.type_graph.prepared_types)
            self.assertTrue(same_type(pending, ptr[i64]))

    def test_qualified_opaque_pointee_can_be_completed_later(self):
        from pythoc.type_graph import prepare_type
        from pythoc.type_resolver import TypeReference

        with CompileSession() as session:
            namespace = {}
            qualified = const[volatile[TypeReference('QualifiedOpaque', namespace)]]
            pointer = ptr[qualified]
            self.assertEqual(pointer.get_llvm_type(), ir.IntType(8).as_pointer())
            self.assertNotIn(pointer, session.type_graph.prepared_types)
            with self.assertRaisesRegex(NameError, 'QualifiedOpaque'):
                prepare_type(qualified)
            namespace['QualifiedOpaque'] = i32
            self.assertEqual(pointer.get_llvm_type(), ir.IntType(32).as_pointer())
            self.assertIn(pointer, session.type_graph.prepared_types)
            self.assertTrue(same_type(pointer, ptr[const[volatile[i32]]]))

    def test_pointer_visit_does_not_relax_a_later_by_value_layout_use(self):
        from pythoc import struct
        from pythoc.type_graph import IncompleteRecordError, prepare_type, validate_type_graph
        from pythoc.type_resolver import TypeReference

        with CompileSession():
            qualified = const[TypeReference('RequiredField', {})]
            record = struct['value': qualified, 'address': ptr[qualified]]
            with self.assertRaisesRegex(IncompleteRecordError, 'RequiredField'):
                validate_type_graph(record)
            with self.assertRaisesRegex(NameError, 'RequiredField'):
                prepare_type(record)

    def test_standard_predicate_type_edges_close_recursive_records(self):
        from pythoc.std.refinement import nonnull
        records, proofs = [], []
        for _ in range(2):
            record = create_struct_type([], ['next'],
                                        python_class=type('PredicateNode', (), {}))
            record._field_types = [None]
            proof = nonnull(ptr[record])
            record._field_types = [proof]
            records.append(record)
            proofs.append(proof)
        self.assertTrue(same_type(*records))
        self.assertTrue(same_type(*proofs))
        self.assertEqual(get_type_id(proofs[0]), get_type_id(proofs[1]))
        self.assertTrue(can_convert(*proofs))
