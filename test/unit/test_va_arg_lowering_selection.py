"""Unit tests for platform va_arg lowering selection.

The lowering must match the platform's va_list model exactly: on
arm64-apple-darwin va_list is a plain stack cursor, not the AAPCS
register-save-area struct used on Linux.  Emitting AAPCS reads on
Darwin leaves the register path reading uninitialized memory and only
"works" by stack-garbage luck.
"""

import unittest

from llvmlite import ir

from pythoc import i8, ptr
from pythoc.builder.llvm_simple_builder import LLVMBuilder
from pythoc.builder.abi.varargs import (
    AArch64AAPCSVAArgLowering,
    AArch64DarwinVAArgLowering,
    VoidPtrVAArgLowering,
    X86_64SysVVAArgLowering,
    get_va_arg_lowering,
)
from pythoc.config import config


class TestVAArgLoweringSelection(unittest.TestCase):
    def test_apple_silicon_darwin_uses_stack_cursor(self):
        for triple in (
            'arm64-apple-darwin23.5.0',
            'arm64-apple-macosx14.0',
            'aarch64-apple-darwin',
        ):
            self.assertIsInstance(
                get_va_arg_lowering(triple),
                AArch64DarwinVAArgLowering,
                triple,
            )

    def test_linux_aarch64_uses_aapcs(self):
        self.assertIsInstance(
            get_va_arg_lowering('aarch64-unknown-linux-gnu'),
            AArch64AAPCSVAArgLowering,
        )

    def test_x86_64_uses_sysv(self):
        for triple in ('x86_64-unknown-linux-gnu', 'x86_64-apple-darwin'):
            self.assertIsInstance(
                get_va_arg_lowering(triple),
                X86_64SysVVAArgLowering,
                triple,
            )

    def test_windows_uses_voidptr(self):
        for triple in ('x86_64-w64-windows-gnu', 'aarch64-windows-msvc'):
            self.assertIsInstance(
                get_va_arg_lowering(triple),
                VoidPtrVAArgLowering,
                triple,
            )

    def test_aarch32_pointer_cursor_uses_the_resolved_module_target(self):
        thumb = 'thumbv7em-none-unknown-eabihf'
        for module_triple, configured_triple in (
            (thumb, 'x86_64-unknown-linux-gnu'),
            ('unknown-unknown-unknown', thumb),
        ):
            with self.subTest(module=module_triple, configured=configured_triple):
                with config.override(_target_triple=configured_triple):
                    module = ir.Module()
                    module.triple = module_triple
                    pointer = ir.IntType(8).as_pointer()
                    function = ir.Function(
                        module, ir.FunctionType(ir.VoidType(), [pointer]), 'consume',
                    )
                    entry = function.append_basic_block('entry')
                    builder = LLVMBuilder(ir.IRBuilder(entry))
                    value = builder.va_arg(function.args[0], ptr[i8])
                    builder.ret_void()

                    advance = next(inst for inst in entry.instructions
                                   if inst.name == 'argp.next')
                    self.assertEqual(advance.indices[0].constant, 4)
                    self.assertEqual(value.align, 4)


if __name__ == '__main__':
    unittest.main()
