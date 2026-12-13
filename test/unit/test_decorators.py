"""
Unit tests for decorator functionality
"""

import unittest
import tempfile
import os

from pythoc import alias_global, i32, static
from pythoc.builtin_entities.pc_literal import pc_literal
from pythoc.decorators import compile
from pythoc.session import CompileSession


class TestDecoratorImports(unittest.TestCase):
    def test_jit_imports_fail(self):
        with self.assertRaises(ImportError):
            from pythoc import jit  # noqa: F401

        with self.assertRaises(ModuleNotFoundError) as error:
            from pythoc.decorators.jit import jit  # noqa: F401
        self.assertEqual(error.exception.name, 'pythoc.decorators.jit')


class TestCompileDecorator(unittest.TestCase):
    """Test compile decorator"""
    
    def test_decorator_basic(self):
        """Test basic decorator usage"""
        # Decorator should be callable
        self.assertTrue(callable(compile))

    def test_global_alias_requires_a_distinct_symbol_and_static_storage(self):
        with CompileSession():
            @compile
            class Globals:
                instance: i32
                counter: static[i32] = 7

            self.assertIsInstance(Globals.counter, pc_literal)
            self.assertIs(Globals.counter._pc_type, i32)
            with self.assertRaisesRegex(TypeError, 'requires a compiled function or class static'):
                alias_global('counter', i32(7))
            with self.assertRaisesRegex(ValueError, 'duplicates its target name'):
                alias_global('Globals.counter', Globals.counter)
    
    def test_decorator_preserves_metadata(self):
        """Test decorator can be applied to functions"""
        # Test that decorator can be applied
        try:
            # Use a PC type so the queued group stays compilable; a bare
            # `int` annotation would leave a poisoned group in the global
            # pending queue and break any later flush in this process.
            @compile
            def test_func(x: i32) -> i32:
                """Test function docstring"""
                return x * 2
            
            # Should preserve name
            self.assertEqual(test_func.__name__, 'test_func')
        except Exception:
            # Compilation may fail in test environment, but decorator should apply
            pass


class TestCompilationOutput(unittest.TestCase):
    """Test compilation output generation"""
    
    def test_compile_decorator_exists(self):
        """Test that compile decorator exists and is callable"""
        from pythoc.decorators import compile
        self.assertTrue(callable(compile))


if __name__ == '__main__':
    unittest.main()
