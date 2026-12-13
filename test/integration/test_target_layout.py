"""End-to-end target layout regressions."""

import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

from pythoc import (
    array, compile, f64, i8, i24, i32, i64, i128, offsetof, ptr, simd,
    sizeof, struct, union,
)
from pythoc.utils.cc_utils import find_available_cc


Payload = struct[
    ("payload", union[array[i24, 3]]),
    ("canary", i64),
]

VectorPayload = struct[
    ('tag', i8), ('payload', union[simd[i32, 8]]), ('canary', i64),
]
WidePayload = struct[
    ('tag', i8), ('payload', union[i128]), ('canary', i64),
]


@compile
def layout_size() -> i64:
    return sizeof(Payload)


@compile
def unusual_integer_size() -> i64:
    return sizeof(i24)


@compile
def trailing_field_offset() -> i64:
    return offsetof(Payload, "canary")


@compile
def union_write_preserves_trailing_field() -> i64:
    value: Payload
    value[1] = i64(0x123456789ABCDEF0)
    value[0][0][2] = i24(1)
    return value[1]


@compile
def vector_union_write_preserves_neighbors() -> i64:
    value: VectorPayload
    value.tag = i8(23)
    value.canary = i64(0x123456789ABCDEF0)
    value.payload[0] = simd[i32, 8](7)
    if value.tag != 23 or value.payload[0][7] != 7:
        return -1
    return value.canary


@compile
def wide_union_write_preserves_neighbors() -> i64:
    value: WidePayload
    value.tag = i8(23)
    value.canary = i64(0x123456789ABCDEF0)
    value.payload[0] = i128(1) << 100
    if value.tag != 23 or value.payload[0] != i128(1) << 100:
        return -1
    return value.canary


@compile
def unusual_integer_stride() -> i64:
    values: array[i24, 2]
    return i64(ptr(values[1])) - i64(ptr(values[0]))


class TestTargetLayoutIntegration(unittest.TestCase):
    def test_sizeof_uses_target_allocation_size(self):
        self.assertEqual(unusual_integer_size(), 4)

    def test_sizeof_uses_semantic_allocation_size(self):
        self.assertEqual(layout_size(), 24)

    def test_offsetof_uses_semantic_field_offsets(self):
        self.assertEqual(trailing_field_offset(), 16)

    def test_union_write_does_not_overwrite_adjacent_field(self):
        self.assertEqual(
            union_write_preserves_trailing_field(),
            0x123456789ABCDEF0,
        )

    def test_wide_union_preserves_neighbors(self):
        self.assertEqual(wide_union_write_preserves_neighbors(),
                         0x123456789ABCDEF0)

    def test_vector_union_preserves_neighbors(self):
        self.assertEqual(vector_union_write_preserves_neighbors(),
                         0x123456789ABCDEF0)

    def test_pointer_stride_matches_sizeof(self):
        self.assertEqual(unusual_integer_stride(), unusual_integer_size())

    def test_natural_layout_matches_independent_c_compiler(self):
        source = Path(__file__).parents[1] / 'c_oracles' / 'natural_layout.c'
        with tempfile.TemporaryDirectory(prefix='pc-natural-layout-') as temp:
            executable = str(Path(temp) / 'oracle.exe')
            command = shlex.split(find_available_cc())
            subprocess.run(command + ['-std=c11', str(source), '-o', executable],
                           check=True, capture_output=True, text=True)
            actual = tuple(map(int, subprocess.check_output(
                [executable], text=True).split()))
        scalar = union[i32, f64]
        natural = struct[i8, scalar, array[i32, 2, 3], i8].get_layout()
        vector = union[simd[i32, 4], i8]
        vector_record = struct[i8, vector, i64].get_layout()
        expected = (
            scalar.get_size_bytes(), scalar.get_alignment(),
            natural.allocation_size, natural.alignment,
            *natural.field_offsets[1:],
            vector.get_size_bytes(), vector.get_alignment(),
            vector_record.allocation_size, vector_record.alignment,
            vector_record.field_offsets[2],
        )
        self.assertEqual(actual, expected)


class TestDeferredTarget(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith('linux') and sys.maxsize > 2**32,
                         'requires a 64-bit host and ELF inspection')
    def test_object_body_and_cache_keep_the_registration_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            source = directory / 'deferred.py'
            source.write_text('''\
import sys
from pythoc import compile, i32, i64, ptr, sizeof
from pythoc.session import CompileSession
from pythoc.artifact import LinkPlan
from pythoc.config import config

with CompileSession(), config.override(save_ir=True):
    with config.override(_target_triple=sys.argv[1]):
        @compile
        def pointer_size() -> i32:
            return sizeof(ptr[i64])

    LinkPlan.from_compiled_symbols([pointer_size])
''')
            repository = str(Path(__file__).resolve().parents[2])
            environment = dict(os.environ, PYTHONPATH=repository)
            arm = 'thumbv7em-none-unknown-eabihf'
            ir_path = directory / 'build' / 'deferred.ll'
            obj_path = ir_path.with_suffix('.o')
            deps_path = ir_path.with_suffix('.deps')
            subprocess.run([sys.executable, source, arm], cwd=directory,
                           env=environment, check=True)
            self.assertIn('ret i32 4', ir_path.read_text())
            self.assertIn(arm, deps_path.read_text())
            elf_header = obj_path.read_bytes()[:20]
            self.assertEqual(elf_header[:5], b'\x7fELF\x01')
            self.assertEqual(int.from_bytes(elf_header[18:20], 'little'), 40)

            subprocess.run([sys.executable, source, ''], cwd=directory,
                           env=environment, check=True)
            self.assertIn('ret i32 8', ir_path.read_text())
            self.assertNotIn(arm, deps_path.read_text())
            self.assertEqual(obj_path.read_bytes()[:5], b'\x7fELF\x02')

    def test_explicit_native_abi_needs_only_the_object_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            source = directory / 'payload.py'
            source.write_text('''\
import sys
from pythoc import compile, extern, i32, ptr, sizeof
from pythoc.session import CompileSession
from pythoc.artifact import LinkPlan
from pythoc.artifact.native_abi import NativeABI
from pythoc.config import config

mode = sys.argv[1]
abi = NativeABI()
with CompileSession(), config.override(
        _target_triple='riscv64-none-unknown-elf', target_cpu='generic-rv64',
        target_features='+m,+c', save_ir=True):
    @extern(lib='', native_abi=None if mode == 'implicit_call' else abi)
    def external(value: i32) -> i32:
        pass

    @compile(native_abi=None if mode == 'implicit_definition' else abi)
    def entry(value: i32) -> i32:
        callback = external
        return callback(value + i32(sizeof(ptr[i32])))

    print(LinkPlan.from_compiled_symbols([entry]).obj_files[0])
''')
            repository = str(Path(__file__).resolve().parents[2])
            environment = os.environ.copy()
            environment['PYTHONPATH'] = os.pathsep.join(filter(
                None, (repository, environment.get('PYTHONPATH'))))
            process = subprocess.run(
                [sys.executable, source, 'explicit'], cwd=directory, env=environment,
                check=True, capture_output=True, text=True,
            )
            obj_path = directory / process.stdout.strip()
            ir_path = obj_path.with_suffix('.ll')
            llvm_ir = ir_path.read_text()
            self.assertIn('riscv64-none-unknown-elf', llvm_ir)
            self.assertIn('call i32 @external', llvm_ir)
            self.assertRegex(llvm_ir, r'add i32 .*?, 8')
            elf_header = obj_path.read_bytes()[:20]
            self.assertEqual(elf_header[:5], b'\x7fELF\x02')
            self.assertEqual(int.from_bytes(elf_header[18:20], 'little'), 243)

            lines = source.read_text().splitlines()
            for mode, statement in (
                ('implicit_definition', '    def entry(value: i32) -> i32:'),
                ('implicit_call', '        return callback(value + i32(sizeof(ptr[i32])))'),
            ):
                with self.subTest(mode=mode):
                    workdir = directory / mode
                    workdir.mkdir()
                    result = subprocess.run(
                        [sys.executable, source, mode], cwd=workdir, env=environment,
                        capture_output=True, text=True,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('No native calling convention', result.stderr)
                    self.assertIn(f'payload.py:{lines.index(statement) + 1}:', result.stderr)


if __name__ == "__main__":
    unittest.main()
