"""Exercise narrow integer attributes on both sides of a call."""

from pathlib import Path
import tempfile
import unittest

from pythoc import compile, extern, func, i8, i16, u8, u32
from pythoc.artifact import LinkPlan
from pythoc.artifact.native_abi import NativeABI
from pythoc.config import config
from pythoc.session import CompileSession
from pythoc.target_layout import default_target_triple


BYTE_ABI = NativeABI(parameters=((0, ("zeroext",), 0),))


class TestScalarABI(unittest.TestCase):
    def test_inferred_call_to_explicit_definition(self):
        for triple in ('arm64-apple-darwin', 'x86_64-unknown-linux-gnu'):
            with self.subTest(triple=triple):
                self.check_byte_call(triple)

    def check_byte_call(self, triple):
        with tempfile.TemporaryDirectory() as tmp, CompileSession(), config.override(
                _target_triple=triple, build_dir=tmp, save_ir=True):
            @compile(native_abi=BYTE_ABI, attrs={"noinline"})
            def widen_byte(value: u8) -> u32:
                return u32(value)

            @extern(lib="", name="widen_byte")
            def read_byte(value: u8) -> u32:
                pass

            @compile
            def inferred(rgba: u32) -> u32:
                return read_byte(u8(rgba >> 16))

            obj, = LinkPlan.from_compiled_symbols([inferred, widen_byte]).obj_files
            ir = Path(obj).with_suffix('.ll').read_text()
            self.assertIn('define i32 @widen_byte(i8 zeroext', ir)
            self.assertIn('call i32 @widen_byte(i8 zeroext', ir)
            if triple == default_target_triple():
                self.assertEqual(inferred(0xABCD1234), 0xCD)

    def test_signed_definition_extern_and_callback(self):
        with tempfile.TemporaryDirectory() as tmp, CompileSession(), config.override(
                _target_triple='arm64-apple-darwin', build_dir=tmp, save_ir=True):
            @extern(lib='')
            def narrow(value: i16, *args) -> i8:
                pass

            @compile
            def forward(callback: func[i8, i16], value: i8) -> i8:
                return narrow(callback(value), value)

            obj, = LinkPlan.from_compiled_symbols([forward]).obj_files
            ir = Path(obj).with_suffix('.ll').read_text()
            self.assertRegex(ir, r'define signext i8 @forward\(.*i8 signext')
            self.assertIn('declare signext i8 @narrow(i16 signext', ir)
            self.assertIn('call signext i16 %callback(i8 signext', ir)
            self.assertRegex(ir, r'call signext i8 .*@narrow\(i16 signext [^,]+, i32 ')


if __name__ == '__main__':
    unittest.main()
