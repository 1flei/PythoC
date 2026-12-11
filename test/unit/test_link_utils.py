"""Unit tests for link command construction in utils.link_utils."""

import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from llvmlite import binding, ir

from pythoc.ir_helpers import declare_native_global, define_native_alias, render_native_module
from pythoc.target_layout import _get_target_machine

from pythoc.utils.link_utils import (
    _errno_slot_accessor,
    _preserve_c_errno,
    _write_exports_def,
    build_link_command,
    file_lock,
)


class TestCOFFExports(unittest.TestCase):
    def test_keeps_odr_storage_and_marks_data_exports(self):
        module = ir.Module()
        module.triple = 'x86_64-w64-windows-gnu'
        i32 = ir.IntType(32)
        value, _ = declare_native_global(module, i32, 'Owner.counter', False, None)
        value.linkage = 'weak_odr'
        value.initializer = ir.Constant(i32, 19)
        define_native_alias(module, 'counter_alias', value.name, 'weak', None, None)

        reader = ir.Function(module, ir.FunctionType(i32, []),
                             'pythoc_storage_address_counter')
        reader.linkage = 'weak_odr'
        builder = ir.IRBuilder(reader.append_basic_block())
        builder.ret(builder.load(value))
        # Exercise llvmlite's Windows target creation even on a non-Windows host.
        with patch('llvmlite.binding.targets.os', SimpleNamespace(name='nt')):
            target = _get_target_machine.__wrapped__(module.triple, '', '')
        native_module = binding.parse_assembly(render_native_module(module))
        native_module.verify()

        with tempfile.TemporaryDirectory() as root, patch.object(sys, 'platform', 'win32'):
            object_file = Path(root, 'storage.o')
            object_file.write_bytes(target.emit_object(native_module))
            dll_def = Path(root, 'storage.def')
            self.assertTrue(_write_exports_def(str(dll_def), 'storage.dll', [str(object_file)]))
            exports = dll_def.read_text().splitlines()
            self.assertIn('    Owner.counter DATA', exports)
            self.assertIn('    counter_alias DATA', exports)
            self.assertIn('    pythoc_storage_address_counter', exports)

            extension_def = Path(root, 'extension.def')
            self.assertTrue(_write_exports_def(
                str(extension_def), 'extension.pyd', [str(object_file)],
                prefixes=('pythoc_storage_address_',),
            ))
            self.assertEqual(extension_def.read_text().splitlines()[2:],
                             ['    pythoc_storage_address_counter'])


class TestBuildLinkCommandExtraFlags(unittest.TestCase):
    def test_ordered_inputs_preserve_library_positions_and_archive_policy(self):
        archive = os.path.abspath('local.a')
        ordered = ['-lfoo', archive, '-lfoo']
        cmd = build_link_command(
            [], 'out.so', shared=True, link_objects=[], link_libraries=[],
            ordered_inputs=ordered,
        )
        output_index = cmd.index('-o')
        self.assertEqual(cmd[output_index - len(ordered):output_index], ordered)

    def test_extra_flags_appended_last(self):
        cmd = build_link_command(
            ['a.o'], 'out', link_libraries=[],
            extra_flags=['-Wl,-dead_strip', '-v'],
        )
        self.assertEqual(cmd[-2:], ['-Wl,-dead_strip', '-v'])

    def test_extra_flags_default_off(self):
        with_flags = build_link_command(
            ['a.o'], 'out', link_libraries=[], extra_flags=['-v'],
        )
        without_flags = build_link_command(['a.o'], 'out', link_libraries=[])
        self.assertEqual(with_flags, without_flags + ['-v'])

    def test_extra_flags_shared(self):
        cmd = build_link_command(
            ['a.o'], 'out.so', shared=True, link_libraries=[],
            extra_flags=['-undefined', 'dynamic_lookup'],
        )
        self.assertEqual(cmd[-2:], ['-undefined', 'dynamic_lookup'])


class TestFileLockPreservesErrno(unittest.TestCase):
    def setUp(self):
        self.accessor = _errno_slot_accessor()
        if self.accessor is None:
            self.skipTest('platform errno slot not reachable')
        previous = self._errno()
        self.addCleanup(setattr, self.accessor().contents, 'value', previous)

    def _errno(self):
        return self.accessor().contents.value

    def _hold_lock(self, path, hold_seconds):
        other = open(path, 'a+')
        other.write('x')
        other.flush()
        other.seek(0)
        if sys.platform == 'win32':
            import msvcrt

            msvcrt.locking(other.fileno(), msvcrt.LK_NBLCK, 1)

            def unlock():
                msvcrt.locking(other.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

            def unlock():
                fcntl.flock(other.fileno(), fcntl.LOCK_UN)

        def release_soon():
            time.sleep(hold_seconds)
            unlock()
            other.close()

        threading.Thread(target=release_soon).start()

    def test_preserve_c_errno_restores(self):
        self.accessor().contents.value = 4
        with _preserve_c_errno():
            self.accessor().contents.value = 11
        self.assertEqual(self._errno(), 4)

    def test_file_lock_preserves_the_body_errno_on_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            with file_lock(os.path.join(tmp, 'x.lock')):
                self.accessor().contents.value = 17
            self.assertEqual(self._errno(), 17)

    def test_contended_file_lock_leaves_errno_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            lockpath = os.path.join(tmp, 'x.lock')
            self._hold_lock(lockpath, hold_seconds=0.3)
            self.accessor().contents.value = 0
            with file_lock(lockpath, timeout=30):
                pass
            self.assertEqual(self._errno(), 0)


if __name__ == '__main__':
    unittest.main()
