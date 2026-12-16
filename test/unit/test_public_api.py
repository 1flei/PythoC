"""Public import paths, object identity and lazy loading."""

import importlib
import os
from pathlib import Path
import subprocess
import sys
import unittest
from types import ModuleType

import pythoc


class TestPublicAPI(unittest.TestCase):
    def test_default_language_vocabulary(self):
        expected = set("""
            i8 i16 i32 i64 i128 u8 u16 u32 u64 u128
            f16 bf16 f32 f64 f128 bool void
            ptr array struct union enum func simd
            const static thread_local volatile
            compile inline extern extern_global alias_global
            sizeof offsetof typeof char nullptr pyconst poly instantiate effect
            linear move consume refined refine assume
            seq defer label goto goto_end unreachable va_start va_arg va_end
        """.split())
        namespace = {}
        exec('from pythoc import *', namespace)
        self.assertEqual(set(namespace) - {'__builtins__'}, expected)
        self.assertCountEqual(pythoc.__all__, expected)

    def test_all_integer_widths_share_builtin_types(self):
        from pythoc import i24, u3
        from pythoc.builtin_entities import get_builtin_entity

        self.assertIs(i24, get_builtin_entity('i24'))
        self.assertIs(u3, get_builtin_entity('u3'))
        for prefix in ('i', 'u'):
            for width in range(1, 129):
                name = f'{prefix}{width}'
                entity = get_builtin_entity(name)
                self.assertIsNotNone(entity)
                self.assertIs(getattr(pythoc, name), entity)

    def test_ops_are_original_builtins(self):
        from pythoc import builtin_entities, ops

        self.assertCountEqual(ops.__all__, """
            atomic_load atomic_store atomic_fetch_add atomic_fetch_sub
            atomic_fetch_and atomic_fetch_or atomic_exchange atomic_cas
            atomic_fence simd_splat simd_load simd_store simd_fma
            simd_reduce_add simd_reduce_max simd_bf16_dot
            simd_bf16_dot_packed simd_f32_to_bf16
            bswap popcount ctlz cttz inf inff nan nanf llvm_asm
        """.split())
        for name in ops.__all__:
            self.assertIs(getattr(ops, name), getattr(builtin_entities, name))
            self.assertFalse(hasattr(pythoc, name), name)

    def test_build_uses_original_functions(self):
        from pythoc import artifact, build
        from pythoc.build import output_manager
        from pythoc.utils import build_utils, link_utils

        self.assertCountEqual(build.__all__, """
            compile_to_executable compile_to_static_library
            compile_to_dynamic_library compile_to_python_extension
            export_c_headers linklibrary flush_all_pending_outputs precompile_native_calls
        """.split())
        impls = {
            'linklibrary': link_utils,
            'flush_all_pending_outputs': output_manager,
        }
        for name in build.__all__:
            self.assertIs(getattr(build, name),
                          getattr(impls.get(name, build_utils), name))
            if name not in ('flush_all_pending_outputs', 'precompile_native_calls'):
                self.assertIs(getattr(pythoc, name), getattr(build, name))
                self.assertNotIn(name, pythoc.__all__)
        self.assertFalse(hasattr(pythoc, 'flush_all_pending_outputs'))
        self.assertFalse(hasattr(pythoc, 'precompile_native_calls'))
        self.assertCountEqual(artifact.__all__, """
            ArtifactKind ArtifactPhase ArtifactPlan ArtifactRole ArtifactStep
            ExportSpec LinkPlan LinkScope LoadedArtifact NativeArtifact
            build_artifact
        """.split())
        for name in artifact.__all__:
            self.assertFalse(hasattr(build, name), name)
            self.assertFalse(hasattr(pythoc, name), name)

    def test_tool_paths_and_removed_facades(self):
        from pythoc import artifact, builtin_entities, meta, session
        from pythoc import target_layout, utils
        from pythoc.cimport import cimport

        self.assertEqual(session.__all__, ['CompileSession'])
        self.assertCountEqual(target_layout.__all__, (
            'TypeLayout', 'TargetLayout',
            'get_type_layout', 'get_target_layout',
        ))
        self.assertTrue(callable(cimport))
        self.assertIsInstance(pythoc.cimport, ModuleType)
        self.assertEqual(pythoc.cimport.__all__, ['cimport'])
        self.assertEqual(utils.__all__, [])
        self.assertTrue(callable(meta.compile_ast))
        self.assertNotIn('compile_ast', meta.__all__)
        self.assertFalse(hasattr(artifact, 'plan_artifact_tasks'))
        for name in builtin_entities.__all__:
            self.assertTrue(hasattr(builtin_entities, name), name)
        for name in (*session.__all__, *target_layout.__all__, *"""
            TYPE_MAP get_builtin_entity pc_literal LLVMCompiler get_compiler
            clear_registry mark_type_defined register_forward_ref_callback
            plan_artifact_tasks analyze_function get_llvm_version
            print_module_info validate_ir compare_performance
            disassemble_to_native create_build_info info hello cimport_header
            cimport_source __author__ annotations
        """.split()):
            self.assertFalse(hasattr(pythoc, name), name)
        self.assertFalse(hasattr(pythoc.cimport, 'cimport_header'))
        self.assertFalse(hasattr(pythoc.cimport, 'cimport_source'))

    def test_star_import_does_not_load_optional_packages(self):
        package_root = Path(pythoc.__file__).resolve().parents[1]
        env = {**os.environ, "PYTHONPATH": str(package_root)}
        subprocess.run([sys.executable, __file__, 'check_lazy_imports'],
                       env=env, check=True)


def check_lazy_imports():
    from pythoc import config, effect

    lazy = {'pythoc.libc', 'pythoc.meta', 'pythoc.std', 'pythoc.cimport'}
    assert lazy.isdisjoint(sys.modules)
    exec('from pythoc import *', {})
    assert lazy.isdisjoint(sys.modules)

    from pythoc import libc

    assert libc.__all__ == []
    assert not any(name.startswith('pythoc.libc.') for name in sys.modules)
    from pythoc.libc import setjmp, signal, time

    for module in (setjmp, signal, time):
        assert isinstance(module, ModuleType)
    assert not hasattr(libc, 'printf')
    assert pythoc.effect is effect
    assert effect is importlib.import_module('pythoc.effect').effect
    assert pythoc.config is config
    assert config is importlib.import_module('pythoc.config').config


if __name__ == '__main__':
    if sys.argv[1:] == ['check_lazy_imports']:
        check_lazy_imports()
    else:
        unittest.main()
