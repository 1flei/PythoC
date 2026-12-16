"""Type conversion at the LLVM value boundary."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from llvmlite import ir

from pythoc import func, i32, i64, ptr, void
from pythoc.builtin_entities.python_type import PythonType
from pythoc.builtin_entities.struct import create_struct_type
from pythoc.session import CompileSession
from pythoc.type_descriptor import can_convert
from pythoc.type_converter import TypeConverter
from pythoc.valueref import wrap_value


class TypeLoweringTest(unittest.TestCase):
    def setUp(self):
        from contextlib import ExitStack
        from pythoc.logger import logger

        contexts = ExitStack()
        self.addCleanup(contexts.close)
        contexts.enter_context(patch.object(logger, 'raise_on_error', True))
        contexts.enter_context(CompileSession())

    def test_null_pointer_is_valid_function_pointer_value(self):
        null = wrap_value(ir.Constant(ir.PointerType(ir.IntType(8)), None),
                          kind='value', type_hint=ptr[void])
        self.assertTrue(can_convert(ptr[void], func[i32, i32], value=null))
        self.assertFalse(can_convert(ptr[void], func[i32, i32]))

    def test_constant_integer_casts_decode_source_bits_once(self):
        from pythoc import i8, u8, u64, f64
        from pythoc.builder import NullBuilder
        from pythoc.type_descriptor import integer_value

        converter = TypeConverter(SimpleNamespace(module=ir.Module(), builder=NullBuilder()))
        for source, value, target, expected in (
                (i8, -1, i64, -1), (i8, -128, i64, -128),
                (i8, -1, u64, (1 << 64) - 1), (u8, -1, i64, 255),
                (i8, -1, f64, -1.0)):
            with self.subTest(source=source, target=target):
                ref = wrap_value(ir.Constant(source.get_llvm_type(), value),
                                 kind='value', type_hint=source)
                result = converter.convert(ref, target).ir_value.constant
                if target is not f64:
                    result = integer_value(target, result)
                self.assertEqual(result, expected)

    def test_pyconst_checks_interpret_signed_and_boolean_constants(self):
        from pythoc import i8, bool as pc_bool
        signed = wrap_value(ir.Constant(i8.get_llvm_type(), 232),
                            kind='value', type_hint=i8)
        boolean = wrap_value(ir.Constant(pc_bool.get_llvm_type(), 1),
                             kind='value', type_hint=pc_bool)
        self.assertTrue(can_convert(i8, PythonType.wrap(-24, is_constant=True),
                                    value=signed))
        self.assertTrue(can_convert(pc_bool, PythonType.wrap(True, is_constant=True),
                                    value=boolean))

    def test_conversion_materializes_a_scalar_place_before_same_type_fast_path(self):
        module = ir.Module()
        function = ir.Function(module, ir.FunctionType(ir.VoidType(), []), name='place')
        builder = ir.IRBuilder(function.append_basic_block('entry'))
        address = builder.alloca(i32.get_llvm_type())
        value = wrap_value(address, kind='address', type_hint=i32, address=address)
        result = TypeConverter(SimpleNamespace(module=module, builder=builder)).convert(value, i32)
        self.assertEqual(result.ir_value.type, i32.get_llvm_type())
        self.assertEqual(result.ir_value.opname, 'load')

    def test_same_semantic_pointer_can_need_backend_bitcast(self):
        record = create_struct_type([i32], ['value'],
                                    python_class=type('LateRecord', (), {}))
        pointer = ptr[record]
        module = ir.Module(name='type_relation_pointer')
        function = ir.Function(module, ir.FunctionType(ir.VoidType(), []),
                               name='test')
        builder = ir.IRBuilder(function.append_basic_block('entry'))
        visitor = SimpleNamespace(builder=builder, module=module)
        source = wrap_value(ir.Constant(ir.PointerType(ir.IntType(8)), None),
                            kind='value', type_hint=pointer)
        converted = TypeConverter(visitor).convert(source, pointer)
        self.assertEqual(converted.ir_value.type,
                         pointer.get_llvm_type(module.context))
