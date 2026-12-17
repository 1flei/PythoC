"""Exercise Python call adapters in fresh processes with private build roots."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from pythoc import compile, compile_to_python_extension, config, i32
from pythoc.session import CompileSession


FIXTURES = Path(__file__).resolve().parent / 'fixtures'
CACHE = FIXTURES / 'native_cache'
FACTORIES = FIXTURES / 'factory_cache'


class TestNativeCache(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cwd = Path(directory.name).resolve()

    def stage(self, fixture, name='sample.py'):
        path = self.cwd / name
        shutil.copyfile(fixture, path)
        return path

    def run_script(self, script='sample.py', **settings):
        env = os.environ.copy()
        for key in ('PC_BUILD_DIR', 'PC_NATIVE_MANIFEST', 'PYTHOC_NATIVE_MANIFEST',
                    'COLD', 'EXPECT_FALLBACK'):
            env.pop(key, None)
        env.update(settings)
        env['PYTHONPATH'] = str(Path(__file__).resolve().parents[2])
        result = subprocess.run([sys.executable, script], cwd=self.cwd, env=env,
                                capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_specialized_cache_hit_skips_lazy_import(self):
        self.stage(CACHE / 'specialized.py')
        for version, expected in [('v1', '43'), ('v2', '52')]:
            with self.subTest(version=version):
                self.stage(CACHE / f'model_{version}.py', 'model.py')
                self.run_script(VERSION=version, EXPECTED=expected, COLD='1')
                self.run_script(VERSION=version, EXPECTED=expected)

    def test_lazy_dependency_change_invalidates_the_call(self):
        self.stage(CACHE / 'lazy_call.py')
        self.stage(FACTORIES / 'shared_definition.py', 'operations.py')
        self.run_script(EXPECTED='40', COLD='1')
        self.run_script(EXPECTED='40')
        self.stage(FACTORIES / 'updated_definition.py', 'operations.py')
        self.run_script(EXPECTED='41', COLD='1')

    def test_changed_record_definition_rebuilds_user_from_source_edge(self):
        self.stage(CACHE / 'record_size.py')
        model = self.stage(CACHE / 'model_v1.py', 'model.py')
        self.run_script(EXPECTED='4')
        deps = json.loads((self.cwd / 'build/sample.deps').read_text())
        self.assertNotIn('registration_identities', deps)
        self.assertTrue(any(edge['dependency_type'] == 'source_embed'
                            and deps['group_keys'][edge['target_group_idx']][0] == str(model)
                            for edge in deps['group_dependencies']))
        self.stage(CACHE / 'model_v2.py', 'model.py')
        self.run_script(EXPECTED='8')

    def test_scoped_build_and_deferred_calls(self):
        self.stage(CACHE / 'scoped_build.py')
        self.run_script(PC_BUILD_DIR='target')

    @unittest.skipIf(sys.platform == 'win32', 'creating symlinks requires privileges')
    def test_generated_and_decorated_functions_share_a_symlinked_module(self):
        real = self.cwd / 'real'
        real.mkdir()
        (self.cwd / 'linked').symlink_to(real, target_is_directory=True)
        self.stage(CACHE / 'functions.py', 'real/functions.py')
        self.run_script('linked/functions.py')

    def test_standalone_needs_no_source_or_manifest(self):
        source = self.stage(CACHE / 'build_host.py')
        self.run_script(PC_BUILD_DIR='artifacts')
        self.assertFalse((self.cwd / 'build').exists())
        self.assertFalse(list(self.cwd.rglob('_pythoc_manifest.json')))
        source.unlink()
        result = subprocess.run([sys.executable, '-IS', CACHE / 'use_host.py'],
                                cwd=self.cwd, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_new_extension_root_keeps_cached_class_dependencies(self):
        self.stage(CACHE / 'shared_vector.py')
        self.run_script(VERSION='v1')
        # Only the entry suffix changes. Both Box users still need Vector.
        self.run_script(VERSION='v2')

    def test_extension_rejects_ambiguous_python_names(self):
        def create(suffix):
            @compile(suffix=suffix)
            def answer() -> i32:
                return 42
            return answer

        with CompileSession(), config.override(build_dir=self.cwd):
            with self.assertRaisesRegex(ValueError, 'duplicate Python extension export: answer'):
                compile_to_python_extension(create('one'), create('two'))

    def test_relocated_adapter_binds_only_with_compatible_literal_abi(self):
        self.stage(CACHE / 'installed.py')
        self.run_script(PC_BUILD_DIR='producer')
        (self.cwd / 'producer').rename(self.cwd / 'relocated')
        manifest = self.cwd / 'relocated' / '_pythoc_manifest.json'
        self.run_script(PC_BUILD_DIR='consumer', PC_NATIVE_MANIFEST=str(manifest))
        self.assertFalse((self.cwd / 'consumer' / 'sample.o').exists())

        # A matching export with no literal ABI must fall back before loading the library.
        legacy = json.loads(manifest.read_text())
        del legacy['literal_abi']
        legacy['extension'] = 'missing.so'
        manifest.write_text(json.dumps(legacy))
        self.run_script(PC_BUILD_DIR='fallback', PC_NATIVE_MANIFEST=str(manifest),
                        PC_PYTHON_BUILTIN_RETURNS='1', EXPECT_FALLBACK='1')

    def test_unrelated_manifest_defers_runtime_until_first_call(self):
        self.stage(CACHE / 'installed.py')
        manifest = self.cwd / 'unrelated.json'
        manifest.write_text(json.dumps({'schema': 1, 'exports': {}}))
        self.run_script(PC_BUILD_DIR='consumer', PC_NATIVE_MANIFEST=str(manifest),
                        EXPECT_FALLBACK='1')


if __name__ == '__main__':
    unittest.main()
