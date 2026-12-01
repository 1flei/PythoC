"""Default pipelines must optimize code while preserving observable behavior."""

import ctypes
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from llvmlite import binding, ir
from pythoc.build.output_manager import OutputManager, _CompileResult
from pythoc.compiler import LLVMCompiler
from pythoc.config import config
from pythoc.logger import logger
from pythoc.optimization import optimize_ir, optimization_identity


def sample_module():
    compiler = LLVMCompiler()
    module = compiler.module
    word = ir.IntType(64)
    helper = ir.Function(module, ir.FunctionType(word, [word]), name='helper')
    helper.linkage = 'internal'
    builder = ir.IRBuilder(helper.append_basic_block('entry'))
    builder.ret(builder.add(helper.args[0], ir.Constant(word, 7)))
    caller = ir.Function(module, helper.function_type, name='evaluate')
    builder = ir.IRBuilder(caller.append_basic_block('entry'))
    builder.ret(builder.call(helper, caller.args))
    return compiler


class OptimizationTest(unittest.TestCase):
    def test_native_group_parses_once_and_verifies_each_ir_version(self):
        for level, discard, checks in ((0, False, 1), (0, True, 2), (2, False, 2)):
            with (self.subTest(level=level, discard=discard),
                  tempfile.TemporaryDirectory() as directory,
                  config.override(opt_level=level, _discard_unused_definitions=discard,
                                  save_ir=False, save_unopt_ir=False)):
                compiler = sample_module()
                manager = OutputManager()
                stem = Path(directory, 'sample')
                source = str(stem.with_suffix('.py'))
                key = (source, None, None, None)
                obj = stem.with_suffix('.o')
                group = manager.get_or_create_group(
                    key, compiler, str(stem.with_suffix('.ll')), str(obj), None, source)
                with (patch.object(compiler, 'get_unoptimized_ir',
                                   wraps=compiler.get_unoptimized_ir) as render,
                      patch.object(binding, 'parse_assembly',
                                   wraps=binding.parse_assembly) as parse,
                      patch.object(binding.ModuleRef, 'verify', autospec=True,
                                   side_effect=binding.ModuleRef.verify) as verify,
                      patch.object(binding.Target, 'create_target_machine', autospec=True,
                                   side_effect=binding.Target.create_target_machine) as machine,
                      patch.object(binding.ModuleRef, '__str__',
                                   side_effect=AssertionError('unexpected IR text output'))):
                    compiled = _CompileResult(2, {'helper', 'evaluate'})
                    manager._publish_group_object(key, group, compiled)
                render.assert_called_once_with()
                parse.assert_called_once()
                machine.assert_called_once()
                self.assertEqual(machine.call_args.kwargs['codemodel'], 'default')
                self.assertEqual(verify.call_count, checks)
                self.assertTrue(obj.stat().st_size)

    def test_text_emitter_and_saved_ir_share_the_same_optimized_text(self):
        emitter = Mock(identity='test-llvm-text')
        with tempfile.TemporaryDirectory() as directory, config.override(_object_emitter=emitter):
            compiler = sample_module()
            out = Path(directory, 'sample.o')
            raw = out.with_suffix('.unopt.ll')
            opt = out.with_suffix('.ll')
            with patch.object(binding.ModuleRef, '__str__', autospec=True,
                              side_effect=binding.ModuleRef.__str__) as printed:
                compiler.compile_to_object(out, optimization_level=2,
                                           unopt_ir_file=raw, ir_file=opt)
                self.assertEqual(compiler.get_ir(), opt.read_text())
            printed.assert_called_once()
            emitter.emit.assert_called_once_with(opt.read_text(), out)
            self.assertIn('call i64', raw.read_text())
            self.assertNotIn('call i64', opt.read_text())

    def test_failed_verification_dumps_the_exact_input_before_emission(self):
        source = ('define i32 @bad(i1 %cond) {\n'
                  'entry: br i1 %cond, label %yes, label %exit\n'
                  'yes: %x = add i32 1, 2\n br label %exit\n'
                  'exit: ret i32 %x\n}\n')
        compiler = LLVMCompiler()
        with (tempfile.TemporaryDirectory() as directory,
              patch.object(tempfile, 'tempdir', directory),
              patch.object(logger, 'raise_on_error', True),
              patch.object(compiler, 'get_unoptimized_ir', return_value=source) as render):
            out = Path(directory, 'bad.o')
            with self.assertRaisesRegex(RuntimeError, 'does not dominate'):
                compiler.compile_to_object(out, optimization_level=2)
            render.assert_called_once_with()
            dump, = Path(directory).glob('pythoc_error_*.ll')
            self.assertEqual(dump.read_text(), source)
            self.assertFalse(out.exists())

    def test_o0_retains_calls_and_o2_inlines_ordinary_helpers(self):
        source = str(sample_module().module)
        with binding.parse_assembly(optimize_ir(source, 0)) as module:
            self.assertIn('call', str(module.get_function('evaluate')))
        with binding.parse_assembly(optimize_ir(source, 2)) as module:
            body = str(module.get_function('evaluate'))
            self.assertNotIn('call', body)
            self.assertIn('add', body)

    def test_o0_discard_removes_only_unreferenced_definitions(self):
        source = str(sample_module().module) + '\ndefine internal void @unused() { ret void }'
        with config.override(_discard_unused_definitions=False):
            self.assertIn('@unused(', optimize_ir(source, 0))
        with config.override(_discard_unused_definitions=True):
            text = optimize_ir(source, 0)
        self.assertNotIn('@unused(', text)
        self.assertIn('call i64 @helper(', text)

    def test_all_levels_execute_with_identical_results(self):
        for level in range(4):
            with self.subTest(level=level):
                compiler = sample_module()
                compiler.optimize_module(level)
                module = binding.parse_assembly(compiler.get_ir())
                target = binding.Target.from_triple(module.triple)
                machine = target.create_target_machine()
                with binding.create_mcjit_compiler(module, machine) as engine:
                    engine.finalize_object()
                    function = ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_int64)(
                        engine.get_function_address('evaluate'))
                    for value in [-1000, -7, 0, 17, 1 << 40]:
                        self.assertEqual(function(value), value + 7)

    @unittest.skipUnless(hasattr(binding, 'create_pass_manager_builder'),
                         'legacy pass manager is not present')
    def test_legacy_fallback_runs_the_real_installed_pipeline(self):
        with patch('pythoc.optimization._HAS_DEFAULT_NEW_PM', False):
            self.test_all_levels_execute_with_identical_results()
            self.test_o0_retains_calls_and_o2_inlines_ordinary_helpers()

    def test_invalid_levels_fail_before_entering_llvm(self):
        compiler = sample_module()
        source = compiler.get_ir()
        for level in [-1, 4, True, 2.0, None]:
            with self.subTest(level=level), patch.object(binding, 'parse_assembly') as parse:
                with self.assertRaisesRegex(ValueError, 'integer from 0 to 3'):
                    optimize_ir(source, level)
                with self.assertRaisesRegex(ValueError, 'integer from 0 to 3'):
                    compiler.optimize_module(level)
                parse.assert_not_called()

    def test_identity_distinguishes_output_affecting_settings(self):
        self.assertNotEqual(optimization_identity(0), optimization_identity(2))
        self.assertIn('llvmlite=', optimization_identity(2))
        self.assertIn('llvm=', optimization_identity(2))

    def test_invalid_ir_is_not_silently_retried(self):
        with self.assertRaises(RuntimeError):
            optimize_ir('not LLVM IR', 2)


if __name__ == '__main__':
    unittest.main()
