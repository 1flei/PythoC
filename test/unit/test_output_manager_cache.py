"""Unit tests for OutputManager cached-object coverage checks.

Regression: the phase-split compile task (Phase 2) re-checks the cache
after the codegen phase has already drained the pending compilation queue.
With an empty pending queue the coverage check used to return True
unconditionally, discarding freshly generated IR and keeping a stale
on-disk object whose AST content hash no longer matches.
"""

import ast
import hashlib
import os
import tempfile
import unittest

from pythoc.build.deps import get_dependency_tracker
from pythoc.build.output_manager import OutputManager, _CompileIteration
from pythoc.context import FunctionBindingState
from pythoc.registry import FunctionInfo


def _combined_hash(hashes):
    combined = '|'.join(sorted(hashes))
    return hashlib.sha256(combined.encode('utf-8')).hexdigest()[:16]


class TestCompileGroupScope(unittest.TestCase):
    def test_repeated_registration_leaves_object_selection_to_flush(self):
        from unittest.mock import patch

        from pythoc import compile, i32
        from pythoc.build.output_manager import get_output_manager
        from pythoc.session import CompileSession

        def define():
            @compile(suffix='shared')
            def answer() -> i32:
                return 42

            return answer

        with CompileSession():
            first = define()
            with patch.object(get_output_manager(), '_group_object_cache_hit') as check:
                second = define()
            self.assertIs(first._func_info, second._func_info)
            check.assert_not_called()

    def test_injects_only_referenced_names_and_preserves_captures(self):
        names = ('first', 'forward', 'shadowed', 'unused')
        group = {name: object() for name in names}
        captured = object()
        bindings = FunctionBindingState(
            referenced_names=frozenset(('forward', 'shadowed', 'missing')),
            compilation_globals={'shadowed': captured},
        )
        info = FunctionInfo('first', 'module.py', binding_state=bindings)

        OutputManager()._inject_group_scope(_CompileIteration([(None, info)]), group)

        self.assertEqual(info.compilation_globals,
                         {'forward': group['forward'], 'shadowed': captured})


class TestCachedObjectCoversPendingSymbols(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pythoc_om_cache_')
        self.source_file = os.path.join(self.tmpdir, 'mod.py')
        with open(self.source_file, 'w') as f:
            f.write('# fake source\n')
        self.obj_file = os.path.join(self.tmpdir, 'mod.o')
        with open(self.obj_file, 'wb') as f:
            f.write(b'fake object')
        self.group_key = (self.source_file, None, None, None)
        self.om = OutputManager()
        self.tracker = get_dependency_tracker()

    def _save_cached_deps(self, hashes, symbols=('f',)):
        from pythoc.compiler import target_machine_identity

        group_deps = self.tracker.get_or_create_group_deps(self.group_key)
        group_deps.ast_content_hash = _combined_hash(hashes)
        group_deps.compiled_symbols = sorted(symbols)
        from pythoc.config import config
        from pythoc.optimization import optimization_identity
        from pythoc.compiler import object_codegen_settings
        (group_deps.target_triple, group_deps.object_module_flags,
         group_deps.object_emitter, group_deps.object_settings) = object_codegen_settings()
        group_deps.optimization_identity = optimization_identity(
            int(config.opt_level))
        (
            group_deps.target_cpu,
            group_deps.target_features,
        ) = target_machine_identity()
        self.tracker.save_deps(self.group_key, self.obj_file)

    def _group(self, hashes):
        return {
            'obj_file': self.obj_file,
            'source_file': self.source_file,
            '_ast_content_hashes': list(hashes),
        }

    def test_object_without_dependency_identity_is_not_covered(self):
        group = self._group([])
        self.assertFalse(
            self.om._cached_object_covers_pending_symbols(self.group_key, group)
        )

    def test_drained_pending_with_matching_hash_is_covered(self):
        # Phase-2 re-check after codegen drained the queue: same content.
        self._save_cached_deps(['aaa'])
        group = self._group(['aaa'])
        self.assertTrue(
            self.om._cached_object_covers_pending_symbols(self.group_key, group)
        )

    def test_drained_pending_with_changed_hash_is_not_covered(self):
        # Phase-2 re-check after codegen drained the queue: the on-disk
        # object was built from a different AST and must not be reused.
        self._save_cached_deps(['old-hash'])
        group = self._group(['new-hash'])
        self.assertFalse(
            self.om._cached_object_covers_pending_symbols(self.group_key, group)
        )

    def test_current_hashes_without_cached_hash_is_not_covered(self):
        # An older .deps file that never recorded an AST hash must not
        # cover a group that now tracks one (captured-constant fingerprint).
        group = self._group(['aaa'])
        self.assertFalse(
            self.om._cached_object_covers_pending_symbols(self.group_key, group)
        )

    def test_dependency_manifest_excludes_registration_graphs(self):
        import json
        from pathlib import Path

        self._save_cached_deps(['unchanged'])
        deps = json.loads(Path(self.tracker.get_deps_file_path(self.obj_file)).read_bytes())
        self.assertNotIn('registration_identities', deps)
        self.assertTrue(self.om._cached_object_covers_pending_symbols(
            self.group_key, self._group(['unchanged'])))

    def test_disk_snapshot_reused_until_file_changes(self):
        import json
        from unittest.mock import patch

        self._save_cached_deps(['same'], symbols=('first',))
        path = self.tracker.get_deps_file_path(self.obj_file)
        with patch('pythoc.build.deps.json.load', wraps=json.load) as load:
            self.assertTrue(self.om._cached_object_covers_pending_symbols(
                self.group_key, self._group(['same'])))
            self.assertEqual(self.tracker.load_deps(self.obj_file).compiled_symbols, ['first'])
            self.assertEqual(load.call_count, 1)

            # An independent compiler can publish a same-size replacement.
            saved = os.stat(path)
            with open(path) as stream:
                updated = stream.read().replace('"first"', '"other"')
            with open(path + '.new', 'w') as stream:
                stream.write(updated)
            os.utime(path + '.new', ns=(saved.st_atime_ns, saved.st_mtime_ns))
            os.replace(path + '.new', path)
            self.assertEqual(self.tracker.load_deps(self.obj_file).compiled_symbols, ['other'])
            self.assertEqual(load.call_count, 2)
            os.remove(path)
            self.assertIsNone(self.tracker.load_deps(self.obj_file))

    def test_snapshot_uses_consistent_ctime_for_path_and_handle(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        self._save_cached_deps(['same'])
        path = self.tracker.get_deps_file_path(self.obj_file)
        # Windows can report creation time for a path and change time for
        # the open handle, even when they refer to the same file.
        with open(path) as stream:
            handle = os.fstat(stream.fileno())
        path_stat = SimpleNamespace(
            st_dev=handle.st_dev, st_ino=handle.st_ino, st_size=handle.st_size,
            st_mtime_ns=handle.st_mtime_ns, st_ctime_ns=handle.st_ctime_ns - 100,
        )
        with patch('pythoc.build.deps.os.stat', return_value=path_stat):
            first = self.tracker.load_deps(self.obj_file)
            self.assertIsNotNone(first)
            self.assertIs(self.tracker.load_deps(self.obj_file), first)

    def test_changed_target_is_not_covered(self):
        self._save_cached_deps(['aaa'])
        group_deps = self.tracker.get_or_create_group_deps(self.group_key)
        group_deps.target_cpu = 'different-cpu'
        self.tracker.save_deps(self.group_key, self.obj_file)
        self.assertFalse(
            self.om._cached_object_covers_pending_symbols(
                self.group_key, self._group(['aaa']))
        )

    def test_external_emitter_requires_identity_before_reusing_default_object(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from pythoc.config import config
        from pythoc.logger import logger

        self._save_cached_deps(['aaa'])
        group = self._group(['aaa'])
        emitter = SimpleNamespace(emit=Mock())
        with (config.override(_object_emitter=emitter),
              patch.object(logger, 'raise_on_error', True)):
            with self.assertRaisesRegex(ValueError, 'requires a nonempty identity'):
                self.om._cached_object_covers_pending_symbols(self.group_key, group)
            emitter.identity = 'test-emitter'
            self.assertFalse(self.om._cached_object_covers_pending_symbols(self.group_key, group))
            self._save_cached_deps(['aaa'])
            self.assertTrue(self.om._cached_object_covers_pending_symbols(self.group_key, group))

    def test_changed_optimization_level_is_not_covered(self):
        from pythoc.config import config
        self._save_cached_deps(['aaa'])
        with config.override(opt_level=0):
            self.assertFalse(self.om._cached_object_covers_pending_symbols(
                self.group_key, self._group(['aaa'])))

    def test_changed_llvm_version_is_not_covered(self):
        from unittest.mock import patch
        self._save_cached_deps(['aaa'])
        with patch('pythoc.optimization.binding.llvm_version_info', (99, 0, 0)):
            self.assertFalse(self.om._cached_object_covers_pending_symbols(
                self.group_key, self._group(['aaa'])))

    def test_missing_optimization_identity_is_not_covered(self):
        self._save_cached_deps(['aaa'])
        deps = self.tracker.get_or_create_group_deps(self.group_key)
        deps.optimization_identity = None
        self.tracker.save_deps(self.group_key, self.obj_file)
        self.assertFalse(self.om._cached_object_covers_pending_symbols(
            self.group_key, self._group(['aaa'])))

    def test_optimization_identity_is_persisted(self):
        from pythoc.config import config
        from pythoc.optimization import optimization_identity
        self._save_cached_deps(['aaa'])
        self.assertEqual(
            self.tracker.load_deps(self.obj_file).optimization_identity,
            optimization_identity(int(config.opt_level)))


class TestFunctionContentHash(unittest.TestCase):
    def _hash(self, src, user_globals):
        from pythoc.build.cache import function_content_hash
        fn_ast = ast.parse(src).body[0]
        return function_content_hash(fn_ast, user_globals)

    def test_captured_int_is_part_of_hash(self):
        src = "def f():\n    return ptr[i8](addr)\n"
        h1 = self._hash(src, {'ptr': object(), 'i8': object(), 'addr': 0x1000})
        h2 = self._hash(src, {'ptr': object(), 'i8': object(), 'addr': 0x2000})
        self.assertIsNotNone(h1)
        self.assertNotEqual(h1, h2)

    def test_same_captured_int_is_stable(self):
        src = "def f():\n    return ptr[i8](addr)\n"
        g = {'ptr': object(), 'i8': object(), 'addr': 0x1000}
        self.assertEqual(self._hash(src, g), self._hash(src, g))

    def test_types_are_not_fingerprinted(self):
        src = "def f():\n    return ptr[i8](addr)\n"
        h1 = self._hash(src, {'ptr': object(), 'i8': object(), 'addr': 1})
        h2 = self._hash(src, {'ptr': object(), 'i8': object(), 'addr': 1})
        self.assertEqual(h1, h2)

    def test_captured_int_is_reported(self):
        from pythoc.build.cache import fingerprint_function_content
        src = "def f():\n    return ptr[i8](addr)\n"
        fn_ast = ast.parse(src).body[0]
        fp = fingerprint_function_content(
            fn_ast, {'ptr': object(), 'i8': object(), 'addr': 0x1000}
        )
        self.assertEqual(fp.captured, ('addr=4096',))

    def test_uncaptured_names_are_empty(self):
        from pythoc.build.cache import fingerprint_function_content
        src = "def f():\n    return ptr[i8](addr)\n"
        fn_ast = ast.parse(src).body[0]
        fp = fingerprint_function_content(
            fn_ast, {'ptr': object(), 'i8': object()}
        )
        self.assertEqual(fp.captured, ())

    def test_captured_tuple_constant_is_part_of_hash(self):
        src = "def f():\n    return offs[1]\n"
        h1 = self._hash(src, {'offs': (4, 8)})
        h2 = self._hash(src, {'offs': (4, 16)})
        self.assertIsNotNone(h1)
        self.assertNotEqual(h1, h2)

    def test_bound_compile_time_value_counts_as_the_same_constant(self):
        from pythoc.valueref import wrap_python_constant

        src = 'def f():\n    return value[1]\n'
        self.assertEqual(self._hash(src, {'value': wrap_python_constant((4, 8))}),
                         self._hash(src, {'value': (4, 8)}))
        self.assertNotEqual(self._hash(src, {'value': wrap_python_constant((4, 16))}),
                            self._hash(src, {'value': (4, 8)}))

    def test_captured_dict_constant_is_order_insensitive(self):
        src = "def f():\n    return table[1]\n"
        h1 = self._hash(src, {'table': {'a': 1, 'b': 2}})
        h2 = self._hash(src, {'table': {'b': 2, 'a': 1}})
        self.assertEqual(h1, h2)

    def test_nested_constant_container_is_captured(self):
        src = "def f():\n    return cfg[0][1]\n"
        h1 = self._hash(src, {'cfg': [(1, (2, 3))]})
        h2 = self._hash(src, {'cfg': [(1, (2, 4))]})
        self.assertNotEqual(h1, h2)

    def test_unfingerprintable_values_are_not_captured(self):
        from pythoc.build.cache import fingerprint_function_content
        src = "def f():\n    return obj\n"
        fn_ast = ast.parse(src).body[0]
        fp = fingerprint_function_content(fn_ast, {'obj': object()})
        self.assertEqual(fp.captured, ())

    def test_file_backed_fingerprint_ignores_ast(self):
        # include_ast=False: the group's source-file mtime keys the AST, so
        # two different bodies with identical captures fingerprint equally.
        g = {'addr': 7}
        h1 = self._hash("def f():\n    return addr\n", g)
        h2 = self._hash("def f():\n    return addr + 1\n", g)
        self.assertNotEqual(h1, h2)  # default include_ast=True differs
        from pythoc.build.cache import fingerprint_function_content
        a1 = fingerprint_function_content(
            ast.parse("def f():\n    return addr\n").body[0], g,
            include_ast=False)
        a2 = fingerprint_function_content(
            ast.parse("def f():\n    return addr + 1\n").body[0], g,
            include_ast=False)
        self.assertEqual(a1.digest, a2.digest)
        self.assertEqual(a1.captured, ('addr=7',))


class TestNestedCapturedHashFoldsIntoParent(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='pythoc_om_nested_')
        self.source_file = os.path.join(self.tmpdir, 'mod.py')
        with open(self.source_file, 'w') as f:
            f.write('# fake source\n')
        self.obj_file = os.path.join(self.tmpdir, 'mod.o')
        with open(self.obj_file, 'wb') as f:
            f.write(b'fake object')
        self.group_key = (self.source_file, None, None, None)
        self.om = OutputManager()
        self.tracker = get_dependency_tracker()

    def _save_cached_deps(self, hashes, symbols=('f',)):
        group_deps = self.tracker.get_or_create_group_deps(self.group_key)
        group_deps.ast_content_hash = _combined_hash(hashes)
        group_deps.compiled_symbols = sorted(symbols)
        self.tracker.save_deps(self.group_key, self.obj_file)

    def test_record_nested_captured_hash_appends_to_active_parent(self):
        parent = {
            'obj_file': self.obj_file,
            'source_file': self.source_file,
            '_ast_content_hashes': ['parent-hash'],
        }
        self.om._all_groups[self.group_key] = parent
        self.om._active_build_groups.add(self.group_key)
        self.om.record_nested_captured_hash('child-addr-hash')
        self.assertEqual(
            parent['_ast_content_hashes'],
            ['parent-hash', 'child-addr-hash'],
        )

    def test_parent_without_nested_digest_misses_cached_object(self):
        # Process-2 cache check: the parent only has its own AST hash,
        # but the on-disk object was published after a nested captured
        # constant was folded in during codegen.
        self._save_cached_deps(['parent-hash', 'child-addr-hash'])
        group = {
            'obj_file': self.obj_file,
            'source_file': self.source_file,
            '_ast_content_hashes': ['parent-hash'],
        }
        self.assertFalse(
            self.om._cached_object_covers_pending_symbols(self.group_key, group)
        )


if __name__ == '__main__':
    unittest.main()
