"""Target-aware semantic layout tests."""

import ctypes
import unittest
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import patch

from llvmlite import binding, ir

from pythoc import (
    array,
    const,
    f64,
    i8,
    i24,
    i32,
    i64,
    i128,
    linear,
    ptr,
    pyconst,
    simd,
    struct,
    union,
)
from pythoc.config import config
from pythoc.builder.abi import get_target_abi, get_va_arg_lowering
from pythoc.logger import logger
from pythoc.session import CompileSession
from pythoc.target_layout import (
    TargetLayout, TypeLayout, get_target_layout, get_target_machine,
)


class _CStandardRecord(ctypes.Structure):
    _fields_ = [
        ("tag", ctypes.c_uint8),
        ("value", ctypes.c_int64),
    ]


class _CStandardUnion(ctypes.Union):
    _fields_ = [
        ("integer", ctypes.c_int32),
        ("floating", ctypes.c_double),
    ]


class TestTargetLayout(unittest.TestCase):
    def test_implicit_abi_selectors_reject_an_unavailable_convention(self):
        triple = 'riscv64-none-unknown-elf'
        with redirect_stderr(StringIO()), patch.object(logger, 'raise_on_error', True):
            for select in (get_target_abi, get_va_arg_lowering):
                with self.subTest(selector=select.__name__):
                    with self.assertRaisesRegex(ValueError, 'No native calling convention'):
                        select(triple)

    def test_explicit_arm_abi_uses_arm_pointer_layout_inside_host_scope(self):
        record = struct[ptr[i8]]
        pointer = ir.IntType(8).as_pointer()
        with config.override(_target_triple='x86_64-unknown-linux-gnu'):
            abi = get_target_abi('thumbv7em-none-eabihf')
            self.assertEqual(abi.get_type_size(pointer), 4)
            self.assertEqual(abi.get_type_alignment(pointer), 4)
            for var_arg in (False, True):
                with self.subTest(var_arg=var_arg):
                    signature = abi.classify_signature([], record, ir.Context(), var_arg=var_arg)
                    self.assertEqual(signature.result.abi_type, ir.IntType(32))
            self.assertEqual(record.get_layout().allocation_size, 8)

    def test_unusual_integer_distinguishes_storage_and_allocation(self):
        layout = i24.get_layout()

        self.assertEqual(layout.bit_width, 24)
        self.assertEqual(layout.storage_size, 3)
        self.assertEqual(layout.allocation_size, 4)
        self.assertEqual(layout.alignment, 4)
        self.assertEqual(layout.stride, 4)

    def test_array_uses_element_stride(self):
        layout = array[i24, 3].get_layout()

        self.assertEqual(layout.allocation_size, 12)
        self.assertEqual(layout.alignment, 4)
        self.assertEqual(layout.stride, 12)

    def test_struct_exposes_offsets_and_tail_padding(self):
        pc_type = struct[i8, i128]
        layout = pc_type.get_layout()
        llvm_type = pc_type.get_llvm_type()
        target_data = get_target_layout().target_data
        offset = llvm_type.get_element_offset(target_data, 1)
        self.assertEqual(layout.field_offsets, (0, offset))
        self.assertEqual(layout.storage_size, offset + i128.get_size_bytes())
        self.assertEqual(layout.allocation_size, llvm_type.get_abi_size(target_data))
        self.assertEqual(layout.alignment, llvm_type.get_abi_alignment(target_data))

    def test_union_storage_matches_largest_member(self):
        pc_type = union[array[i24, 3], i64]
        layout = pc_type.get_layout()
        llvm_type = pc_type.get_llvm_type()
        target_data = get_target_layout().target_data

        self.assertEqual(layout.field_offsets, (0, 0))
        self.assertEqual(layout.allocation_size, 16)
        self.assertEqual(layout.alignment, 8)
        self.assertEqual(llvm_type.get_abi_size(target_data), 16)
        self.assertEqual(llvm_type.get_abi_alignment(target_data), 8)

    def test_standard_layout_matches_c_oracle(self):
        layout = struct[i8, i64].get_layout()

        self.assertEqual(layout.allocation_size, ctypes.sizeof(_CStandardRecord))
        self.assertEqual(layout.alignment, ctypes.alignment(_CStandardRecord))
        self.assertEqual(
            layout.field_offsets,
            (_CStandardRecord.tag.offset, _CStandardRecord.value.offset),
        )

    def test_standard_union_matches_c_oracle(self):
        pc_type = union[i32, f64]
        layout = pc_type.get_layout()

        self.assertEqual(layout.allocation_size, ctypes.sizeof(_CStandardUnion))
        self.assertEqual(layout.alignment, ctypes.alignment(_CStandardUnion))
        self.assertEqual(
            ctypes.sizeof(pc_type.get_ctypes_type()),
            ctypes.sizeof(_CStandardUnion),
        )
        self.assertEqual(
            ctypes.alignment(pc_type.get_ctypes_type()),
            ctypes.alignment(_CStandardUnion),
        )

    def test_semantic_struct_layout_matches_llvm_oracle(self):
        pc_type = struct[i8, array[i24, 3], union[i64, i128]]
        layout = pc_type.get_layout()
        llvm_type = pc_type.get_llvm_type()
        target_data = get_target_layout().target_data

        self.assertEqual(
            layout.allocation_size,
            llvm_type.get_abi_size(target_data),
        )
        self.assertEqual(
            layout.alignment,
            llvm_type.get_abi_alignment(target_data),
        )

    def test_all_integer_widths_use_target_allocation(self):
        from pythoc.builtin_entities import types
        target_data = get_target_layout().target_data
        for width in range(1, 129):
            for prefix in ('i', 'u'):
                pc_type = getattr(types, f'{prefix}{width}')
                with self.subTest(type=pc_type):
                    llvm_type = pc_type.get_llvm_type()
                    layout = pc_type.get_layout()
                    self.assertEqual(layout.storage_size, (width + 7) // 8)
                    self.assertEqual(layout.bit_width, width)
                    self.assertEqual(pc_type.get_size_bytes(),
                                     llvm_type.get_abi_size(target_data))
                    self.assertEqual(pc_type.get_alignment(),
                                     llvm_type.get_abi_alignment(target_data))

    def test_multidimensional_and_zero_length_arrays(self):
        target_data = get_target_layout().target_data
        # Exercise the internal empty layout without enabling array[T, 0].
        empty = type('EmptyArray', (array,), {
            'element_type': i64, 'dimensions': (0,),
        })
        for pc_type in (array[i24, 2, 3], empty,
                        union[empty], struct[empty, i8]):
            with self.subTest(type=pc_type):
                llvm_type = pc_type.get_llvm_type()
                self.assertEqual(pc_type.get_size_bytes(),
                                 llvm_type.get_abi_size(target_data))
                self.assertEqual(pc_type.get_alignment(),
                                 llvm_type.get_abi_alignment(target_data))

    def test_vectors_and_union_carriers_match_target(self):
        target_data = get_target_layout().target_data
        for lanes in (3, 4, 8, 16):
            vector = simd[i32, lanes]
            for pc_type in (vector, array[vector, 2], union[vector, i8],
                            struct[i8, union[vector], i64]):
                with self.subTest(type=pc_type):
                    llvm_type = pc_type.get_llvm_type()
                    self.assertEqual(pc_type.get_size_bytes(),
                                     llvm_type.get_abi_size(target_data))
                    self.assertEqual(pc_type.get_alignment(),
                                     llvm_type.get_abi_alignment(target_data))

    def test_qualifiers_and_zero_sized_fields(self):
        self.assertEqual(const[i24].get_layout(), i24.get_layout())
        pc_type = struct[pyconst[17], i8, linear, i64]
        self.assertEqual(pc_type.get_layout().field_offsets, (0, 0, 1, 8))
        self.assertEqual(pc_type.get_size_bytes(), 16)

    def test_decorated_recursive_and_forward_array_layout(self):
        with CompileSession():
            @struct
            class NaturalNode:
                value: i64
                next: ptr['NaturalNode']

            @union
            class NaturalUnion:
                nodes: array['NaturalNode', 2]
                value: i64

            self.assertEqual(NaturalNode.get_size_bytes(), 16)
            self.assertEqual(NaturalUnion.get_size_bytes(), 32)
            self.assertEqual(NaturalUnion.get_alignment(), 8)
            self.assertEqual(ctypes.sizeof(NaturalUnion.get_ctypes_type()), 32)

    def test_explicit_member_layout_can_embed_a_record_that_points_back(self):
        with CompileSession():
            @struct
            class Outer:
                child: ptr['AlignedChild']
                value: i32

            @struct(abi_alignment=256)
            class AlignedChild:
                prefix: i8
                parent: Outer

            context = ir.Context()
            outer = Outer.get_llvm_type(context)
            child = outer.elements[0].pointee
            target = get_target_layout()
            self.assertIs(child, AlignedChild.get_llvm_type(context))
            self.assertEqual(target.primitive(child).alignment, 32)
            self.assertEqual(target.primitive(child).allocation_size, 32)
            self.assertEqual(child.get_element_offset(target.target_data, 1, context),
                             AlignedChild.get_layout().field_offsets[1])

    def test_abi_queries_preserve_custom_identified_context(self):
        from pythoc.builder.abi.aarch64 import AArch64ABI
        context = ir.Context()
        named = context.get_identified_type('NaturalABIRecord')
        named.set_body(ir.IntType(8), ir.IntType(128))
        outer = ir.LiteralStructType([ir.IntType(8), named])
        target_data = get_target_layout().target_data
        abi = AArch64ABI()
        self.assertEqual(abi.get_type_size(outer),
                         outer.get_abi_size(target_data, context))
        self.assertEqual(abi.get_type_alignment(outer),
                         outer.get_abi_alignment(target_data, context))

    def test_target_configuration_is_shared_with_compiler(self):
        from pythoc.compiler import LLVMCompiler
        layouts = []
        for mode in ('generic', 'native'):
            with config.override(target_cpu=mode, target_features=mode):
                layout = get_target_layout()
                layouts.append(layout)
                module = LLVMCompiler().module
                self.assertEqual(str(module.data_layout), str(layout.target_data))
                self.assertEqual(str(get_target_machine().target_data),
                                 str(layout.target_data))
        self.assertIsNot(layouts[0], layouts[1])

    def test_synthetic_32_bit_data_layout_has_no_host_pointer_assumption(self):
        from llvmlite import binding
        target = TargetLayout(target_data=binding.create_target_data(
            'e-p:32:32-i64:64-n8:16:32-S128'))
        layout = target.primitive(ir.PointerType(ir.IntType(8)))
        self.assertEqual((layout.allocation_size, layout.alignment), (4, 4))

    def test_missing_alignment_carrier_reports_each_request_at_its_source(self):
        from llvmlite import binding
        from pythoc.logger import logger
        from pythoc.source import SourceLocation

        target = TargetLayout(target_data=binding.create_target_data(
            'e-i64:64-v256:128:128'))
        for line in (3, 7):
            output = StringIO()
            node = SourceLocation('record.py', line)
            with redirect_stderr(output), patch.object(logger, 'raise_on_error', True):
                with self.assertRaisesRegex(ValueError, 'no storage carrier for alignment 32'):
                    target.alignment_carrier(32, node)
            self.assertIn(f'[ERROR] [record.py:{line}]', output.getvalue())

    def test_immutable_primitive_facts_are_queried_only_once(self):
        target = TargetLayout()
        llvm_type = ir.IntType(23)
        with patch.object(binding, 'parse_assembly',
                          wraps=binding.parse_assembly) as parse:
            for _ in range(5):
                self.assertEqual(target.primitive(llvm_type).allocation_size, 4)
        self.assertEqual(parse.call_count, 1)

    def test_identified_type_layout_is_cached_by_storage(self):
        target = TargetLayout(target_data=binding.create_target_data(
            'e-p:64:64-i8:8-n8:16:32:64'))
        first = ir.Context().get_identified_type('Record')
        second = ir.Context().get_identified_type('Record')
        first.set_body(ir.IntType(8), first.as_pointer())
        second.set_body(ir.IntType(8), ir.IntType(16).as_pointer())
        with patch.object(binding, 'parse_assembly',
                          wraps=binding.parse_assembly) as parse:
            self.assertEqual(target.primitive(first).allocation_size, 16)
            self.assertEqual(target.element_offset(second, 1), 8)
            self.assertEqual(parse.call_count, 1)
            second.packed = True
            self.assertEqual(target.primitive(second).allocation_size, 9)
            self.assertEqual(target.element_offset(second, 1), 1)
            self.assertEqual(target.element_offset(first, 1), 8)
            self.assertEqual(parse.call_count, 2)

    def test_pointer_address_spaces_keep_distinct_storage_layouts(self):
        target = TargetLayout(target_data=binding.create_target_data(
            'e-p:64:64-p1:32:32-i8:8-n8:16:32:64'))
        for space, size in ((0, 8), (1, 4)):
            with self.subTest(address_space=space):
                pointer = ir.IntType(16).as_pointer(space)
                record = ir.LiteralStructType((ir.IntType(8), pointer))
                self.assertEqual(target.primitive(pointer).allocation_size, size)
                self.assertEqual(target.primitive(record).allocation_size, 2 * size)
                self.assertEqual(target.element_offset(record, 1), size)

    def test_integer_promotion_uses_value_width_not_allocation(self):
        from pythoc.type_descriptor import common_numeric_type
        self.assertIs(common_numeric_type(i32, i24), i32)
        self.assertIs(common_numeric_type(i24, i32), i32)

    def test_ctypes_rejects_unrepresentable_storage(self):
        for pc_type in (struct[i8, simd[i32, 4]], union[simd[i32, 4]],
                        array[simd[i32, 4], 2]):
            with self.subTest(type=pc_type):
                with self.assertRaisesRegex(TypeError, 'no ctypes representation'):
                    pc_type.get_ctypes_type()

    def test_layout_rejects_invalid_allocation(self):
        for args in ((4, 3, 1, 3), (1, 1, 3, 1), (1, 4, 4, 3),
                     (1, 3, 2, 4), (-1, 0, 1, 0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                TypeLayout(*args)

    def test_callback_pointer_layout_accepts_an_opaque_parameter(self):
        context = ir.Context()
        opaque = context.get_identified_type('OpaqueCallbackArgument')
        callback = ir.FunctionType(ir.IntType(32), [opaque.as_pointer()]).as_pointer()
        layout = TargetLayout().primitive(callback)
        expected = TargetLayout().primitive(ir.IntType(8).as_pointer())
        self.assertEqual((layout.allocation_size, layout.alignment),
                         (expected.allocation_size, expected.alignment))
        self.assertTrue(opaque.is_opaque)

    def test_callback_pointer_layout_preserves_address_space(self):
        from llvmlite import binding
        context = ir.Context()
        opaque = context.get_identified_type('AddressSpaceCallbackArgument')
        callback = ir.FunctionType(ir.VoidType(), [opaque.as_pointer()]).as_pointer(1)
        target = TargetLayout(target_data=binding.create_target_data(
            'e-p:64:64-p1:32:32-i64:64-n8:16:32:64-S128'))
        layout = target.primitive(callback)
        self.assertEqual((layout.allocation_size, layout.alignment), (4, 4))
        self.assertTrue(opaque.is_opaque)

    def test_literal_record_layout_finds_callback_signature_context(self):
        context = ir.Context()
        opaque = context.get_identified_type('LiteralCallbackArgument')
        callback = ir.FunctionType(ir.IntType(32), [opaque.as_pointer()]).as_pointer()
        record = ir.LiteralStructType([callback])
        target = TargetLayout()
        layout = target.primitive(record)
        pointer = target.primitive(ir.IntType(8).as_pointer())
        self.assertEqual((layout.allocation_size, layout.alignment),
                         (pointer.allocation_size, pointer.alignment))
        self.assertTrue(opaque.is_opaque)

    def test_callback_pointer_layout_finds_return_type_context(self):
        context = ir.Context()
        opaque = context.get_identified_type('OpaqueCallbackResult')
        callback = ir.FunctionType(opaque.as_pointer(), []).as_pointer()
        target = TargetLayout()
        actual = target.primitive(callback)
        expected = target.primitive(ir.IntType(8).as_pointer())
        self.assertEqual((actual.allocation_size, actual.alignment),
                         (expected.allocation_size, expected.alignment))
        self.assertTrue(opaque.is_opaque)


if __name__ == "__main__":
    unittest.main()
