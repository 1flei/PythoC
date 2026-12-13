import ast
import os
import sys
import unittest
from unittest.mock import patch

from llvmlite import ir

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pythoc.builtin_entities import array, i32, linear, union
from pythoc.builtin_entities.consume import consume
from pythoc.builtin_entities.python_type import PythonType
from pythoc.builtin_entities.struct import struct
from pythoc.literal_protocol import (
    extract_subscript_items,
    get_mapping_entries,
    get_multidim_subscript_indices,
    get_sequence_elements,
    get_unpack_field_types,
    get_unpack_values,
    is_pc_dict_type,
    is_pc_tuple_type,
    iter_literal_value_refs,
    iter_value_ref_leaves,
    project_tracking_metadata,
    rebuild_mapping_carrier,
    rebuild_sequence_carrier,
    wrap_literal_result,
)
from pythoc.logger import logger
from pythoc.type_descriptor import same_type
from pythoc.valueref import wrap_value


class _MockVisitor:
    @staticmethod
    def _is_linear_type(type_hint):
        return type_hint is linear or getattr(type_hint, "_is_linear", False)


class TestLiteralProtocol(unittest.TestCase):
    def test_tuple_carrier_projects_types_only_when_named(self):
        from pythoc.builtin_entities.pc_tuple import pc_tuple
        from pythoc.type_id import get_type_id

        value = wrap_value(ir.Constant(ir.IntType(32), 7), kind='value', type_hint=i32)
        with patch('pythoc.type_id.get_type_id', wraps=get_type_id) as project:
            carrier = pc_tuple.from_elements([value])
            self.assertEqual(get_sequence_elements(carrier), [value])
            project.assert_not_called()
            self.assertEqual(carrier.__name__, f'pc_tuple[{get_type_id(i32)}]')
            self.assertEqual(carrier.get_name(), carrier.__name__)
            project.assert_called_once_with(i32)

    def test_iter_literal_value_refs_recurses_mapping_and_sequence(self):
        left = wrap_value(object(), kind="value", type_hint=linear, var_name="left", linear_path=())
        right = wrap_value(object(), kind="value", type_hint=linear, var_name="right", linear_path=(1,))

        nested = wrap_literal_result({"token": (left, right)})
        refs = list(iter_literal_value_refs(nested.get_python_value()))

        self.assertEqual([ref.var_name for ref in refs], ["left", "right"])
        self.assertEqual([ref.linear_path for ref in refs], [(), (1,)])

    def test_iter_value_ref_leaves_keeps_non_python_and_recurses_python(self):
        tracked = wrap_value(object(), kind="value", type_hint=linear, var_name="token", linear_path=())
        nested = wrap_literal_result((tracked,))

        direct_refs = list(iter_value_ref_leaves(tracked))
        nested_refs = list(iter_value_ref_leaves(nested))

        self.assertEqual(direct_refs, [tracked])
        self.assertEqual(nested_refs, [tracked])

    def test_get_unpack_values_uses_python_sequence_carrier(self):
        first = wrap_value(object(), kind="value", type_hint=linear, var_name="first", linear_path=())
        second = wrap_value(object(), kind="value", type_hint=linear, var_name="second", linear_path=(1,))

        tuple_value = wrap_literal_result((first, second))
        unpacked = get_unpack_values(None, tuple_value, None)

        self.assertEqual(unpacked[0].var_name, "first")
        self.assertEqual(unpacked[1].var_name, "second")

    def test_unpack_types_distinguish_products_from_overlays_and_scalars(self):
        self.assertEqual(get_unpack_field_types(struct[()]), [])
        self.assertEqual(get_unpack_field_types(array[i32, 0]), [])
        self.assertEqual(get_unpack_field_types(array[i32, 2]), [i32, i32])
        self.assertIsNone(get_unpack_field_types(union[i32, i32]))
        self.assertIsNone(get_unpack_field_types(i32))

    def test_unpack_carrier_types_match_the_values_projected_from_it(self):
        value = wrap_literal_result(((1, 2), 3))
        types = get_unpack_field_types(value.get_pc_type())
        values = get_unpack_values(None, value, None)
        self.assertEqual(len(types), len(values))
        for field_type, field in zip(types, values):
            self.assertTrue(same_type(field_type, field.get_pc_type()))

    def test_get_multidim_subscript_indices_normalizes_python_sequence(self):
        index = wrap_literal_result((1, 2, 3))

        indices = get_multidim_subscript_indices(None, index, None)

        self.assertEqual([item.get_python_value() for item in indices], [1, 2, 3])

    def test_extract_subscript_items_uses_sequence_carrier_path(self):
        tuple_items = wrap_literal_result((i32, linear)).get_python_value()

        self.assertEqual(extract_subscript_items(tuple_items), (i32, linear))

    def test_struct_normalize_subscript_items_accepts_slice_pair_carrier(self):
        named_item = wrap_literal_result(("field", i32)).get_python_value()

        self.assertEqual(struct.normalize_subscript_items(named_item, node=None), (("field", i32),))

    def test_struct_normalize_subscript_items_accepts_tuple_of_slice_pair_carriers(self):
        named_items = wrap_literal_result((("field", i32), ("flag", linear))).get_python_value()

        self.assertEqual(
            struct.normalize_subscript_items(named_items, node=None),
            (("field", i32), ("flag", linear)),
        )

    def test_project_tracking_metadata_extends_child_path(self):
        base = wrap_value(
            object(),
            kind="address",
            type_hint=struct[linear],
            address=object(),
            var_name="resource",
            linear_path=(2,),
        )

        self.assertEqual(project_tracking_metadata(base, 1), ("resource", (2, 1)))

    def test_rebuild_helpers_preserve_carrier_flavor(self):
        tracked = wrap_value(object(), kind="value", type_hint=linear, var_name="token", linear_path=())
        replacement = wrap_value(object(), kind="value", type_hint=linear, var_name="fresh", linear_path=())

        tuple_template = wrap_literal_result((tracked,)).get_python_value()
        rebuilt_tuple = rebuild_sequence_carrier(tuple_template, [replacement])
        self.assertTrue(is_pc_tuple_type(rebuilt_tuple))
        self.assertEqual(get_sequence_elements(rebuilt_tuple), [replacement])

        dict_template = wrap_literal_result({"token": tracked}).get_python_value()
        rebuilt_dict = rebuild_mapping_carrier(
            dict_template,
            [(wrap_literal_result("token"), replacement)],
        )
        self.assertTrue(is_pc_dict_type(rebuilt_dict))
        self.assertEqual(get_mapping_entries(rebuilt_dict)[0][1], replacement)

    def test_consume_accepts_nested_linear_mapping_carrier(self):
        tracked = wrap_value(object(), kind="value", type_hint=linear, var_name="proof", linear_path=())
        dict_value = wrap_literal_result({"token": tracked})
        call_node = ast.parse("consume(x)").body[0].value

        result = consume.handle_type_call(_MockVisitor(), None, [dict_value], call_node)

        self.assertTrue(result.is_python_value())
        self.assertEqual(result.type_hint.get_name(), "void")

    def test_runtime_index_cannot_borrow_a_literal_from_source_ast(self):
        function = ir.Function(ir.Module(),
                               ir.FunctionType(ir.VoidType(), [ir.IntType(32)]),
                               'read')
        index = function.args[0]
        base = PythonType.wrap((10, 20))
        node = ast.parse('values[1]', mode='eval').body
        with patch.object(logger, 'raise_on_error', True):
            with self.assertRaisesRegex(TypeError, 'compile-time constant index'):
                base.handle_subscript(None, None,
                                      wrap_value(index, kind='value', type_hint=i32),
                                      node)

    def test_named_item_syntax_keeps_its_slice_identity(self):
        from types import SimpleNamespace
        from pythoc import func
        from pythoc.ast_visitor.expressions import ExpressionsMixin
        from pythoc.valueref import wrap_python_constant

        visitor = SimpleNamespace(
            visit_expression=lambda node: wrap_python_constant(i32))
        syntax = ast.Slice(lower=ast.Constant('result'),
                           upper=ast.Name(id='i32', ctx=ast.Load()))
        value = ExpressionsMixin.visit_Slice(visitor, syntax).get_python_value()
        self.assertIsInstance(value, slice)
        self.assertEqual((value.start, value.stop), ('result', i32))
        normalized = func.normalize_subscript_items(value, node=None)
        self.assertEqual(normalized, (('result', i32),))
        with self.assertRaisesRegex(
                TypeError, 'return type cannot have a parameter name'):
            func.handle_type_subscript(normalized, node=None)


if __name__ == "__main__":
    unittest.main()
