"""Type identity across compiler registration, artifact paths and interpreters."""

import json
import os
import subprocess
import sys
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from pythoc import i32, i64, ptr
from pythoc.session import CompileSession
from pythoc.type_descriptor import can_convert, same_type
from pythoc.type_id import get_type_id
from pythoc.build.artifact_identity import verify_artifact_identity
from pythoc.utils.naming import NormalizedSuffix, normalize_suffix


class TypeArtifactsTest(unittest.TestCase):
    def setUp(self):
        from contextlib import ExitStack
        from pythoc import config
        from pythoc.logger import logger

        contexts = ExitStack()
        self.addCleanup(contexts.close)
        contexts.enter_context(patch.object(logger, 'raise_on_error', True))
        build = contexts.enter_context(tempfile.TemporaryDirectory())
        contexts.enter_context(config.override(build_dir=build))
        contexts.enter_context(CompileSession())

    def test_record_suffix_identity_survives_a_short_name_collision(self):
        from pythoc import compile

        def record(value):
            @compile(suffix=NormalizedSuffix('same_display', normalize_suffix(value).identity))
            class Record:
                field: i32

                def marker() -> i32:
                    return 1
            return Record

        first, other, repeated = record('a'), record('b'), record('a')
        self.assertTrue(same_type(first, repeated))
        self.assertEqual(get_type_id(first), get_type_id(repeated))
        self.assertFalse(same_type(first, other))
        self.assertNotEqual(get_type_id(first), get_type_id(other))
        self.assertFalse(can_convert(ptr[first], ptr[other]))
        self.assertNotEqual(first.marker._binding.group_key, other.marker._binding.group_key)
        self.assertEqual(first.marker._binding.group_key, repeated.marker._binding.group_key)

    def test_provisional_record_method_uses_authoritative_identity(self):
        import importlib
        from pythoc import compile as pc_compile
        decorators = importlib.import_module('pythoc.decorators.structs')
        original = decorators._create_struct_type
        observed = []
        def capture(*args, **kwargs):
            proxy = kwargs.get('python_class')
            if proxy is not None:
                observed.append(proxy.get_type_id(set()))
                self.assertEqual(observed[-1], get_type_id(proxy))
            return original(*args, **kwargs)
        with patch.object(decorators, '_create_struct_type', side_effect=capture):
            for field in (i32, i64):
                proxy = type('ProvisionalIdentity', (),
                             {'__annotations__': {'value': field}, '__module__': __name__})
                pc_compile(proxy)
        self.assertEqual(len(observed), 2)
        self.assertNotEqual(*observed)

    def test_artifact_suffix_identity_survives_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            obj = str(Path(directory) / 'shared.o')
            so = str(Path(directory) / 'shared.so')
            suffix = ('step', i32)
            normalized = normalize_suffix(suffix)
            verify_artifact_identity(obj, so, scope='meta', suffix=suffix,
                                     effect_suffix='override')
            verify_artifact_identity(obj, so, scope='meta', suffix=normalized,
                                     effect_suffix=normalize_suffix('override'))
            collision = NormalizedSuffix(
                str(normalized), normalize_suffix(('step', i64)).identity)
            with self.assertRaisesRegex(TypeError, 'filename collision'):
                verify_artifact_identity(obj, so, scope='meta', suffix=collision,
                                         effect_suffix='override')

    def test_short_artifact_path_verifies_full_key(self):
        with tempfile.TemporaryDirectory() as directory:
            obj = str(Path(directory) / 'short.o')
            so = str(Path(directory) / 'short.so')
            Path(obj).write_bytes(b'old-object')
            verify_artifact_identity(obj, so, scope=None, suffix=ptr[i32],
                                     effect_suffix=None)
            self.assertFalse(Path(obj).exists())
            self.assertEqual(len(list(Path(directory).glob('short.o.unverified-*'))), 1)
            verify_artifact_identity(obj, so, scope=None, suffix=ptr[i32],
                                     effect_suffix=None)
            with self.assertRaisesRegex(TypeError, 'filename collision'):
                verify_artifact_identity(obj, so, scope=None, suffix=ptr[i64],
                                         effect_suffix=None)

    def test_stable_identity_and_artifact_collision_across_processes(self):
        script = Path(__file__).with_name('fixtures') / 'type_identity.py'
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
            env.pop('PC_BUILD_DIR', None)

            def run(mode):
                return subprocess.run([sys.executable, script, mode], cwd=directory,
                                      env=env, capture_output=True, text=True, timeout=90)

            first, second = run('first'), run('repeat')
            for result in (first, second):
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            first_ids, first_opaque = json.loads(first.stdout)
            second_ids, second_opaque = json.loads(second.stdout)
            self.assertEqual(first_ids, second_ids)
            self.assertNotEqual(first_opaque, second_opaque)
            collision = run('collision')
            self.assertNotEqual(collision.returncode, 0)
            self.assertIn('Artifact filename collision', collision.stderr)

    def test_cyclic_suffix_reuses_artifact(self):
        cycle = []
        cycle.append(cycle)
        with tempfile.TemporaryDirectory() as directory:
            obj, so = str(Path(directory) / 'cycle.o'), str(Path(directory) / 'cycle.so')
            for _ in range(2):
                verify_artifact_identity(obj, so, scope=None, suffix=cycle, effect_suffix=None)
