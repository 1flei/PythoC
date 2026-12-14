"""Check source locations on inline and yield expansion errors."""

from contextlib import redirect_stderr
from io import StringIO
import unittest
from unittest.mock import patch

from pythoc import compile, i32, inline, seq
from pythoc.build import flush_all_pending_outputs
from pythoc.logger import logger
from pythoc.session import CompileSession


class ExpansionDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        errors = patch.object(logger, 'raise_on_error', True)
        errors.start()
        self.addCleanup(errors.stop)

    def test_yield_diagnoses_zero_step_at_call(self):
        output = StringIO()
        with CompileSession(), redirect_stderr(output), self.assertRaisesRegex(
                ValueError, 'step cannot be zero'):
            @compile(diagnose_at_call=True)
            def invalid(n: i32) -> i32:
                for i in seq(0, n, 0):
                    yield i

            @compile
            def caller(n: i32) -> i32:
                for i in invalid(n):
                    return i
                return 0

            flush_all_pending_outputs()

        line = caller.__wrapped__.__code__.co_firstlineno + 2
        self.assertIn(f'[test_expansion_diagnostics.py:{line}:13]', output.getvalue())

    def test_inline_diagnostic_location(self):
        for at_call in (False, True):
            output = StringIO()
            with (self.subTest(at_call=at_call), CompileSession(), redirect_stderr(output),
                  self.assertRaisesRegex(TypeError, 'compile-time Python integer')):
                @inline(diagnose_at_call=at_call)
                def invalid(n):
                    return seq(0, n, 0.5)

                @compile
                def caller(n: i32) -> i32:
                    return invalid(n)

                flush_all_pending_outputs()

            origin = caller if at_call else invalid
            line = origin.__wrapped__.__code__.co_firstlineno + 2
            self.assertIn(f'[test_expansion_diagnostics.py:{line}:11]', output.getvalue())

    def test_native_function_has_no_expansion(self):
        with CompileSession(), redirect_stderr(StringIO()), self.assertRaisesRegex(
                TypeError, 'requires a function with yield'):
            @compile(diagnose_at_call=True)
            def native(n: i32) -> i32:
                return n
