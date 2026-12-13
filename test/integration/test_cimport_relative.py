"""C imports resolve caller-relative inputs and export to the caller."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from pythoc.cimport_clang import is_clang_backend_available


PROGRAM = """\
from pythoc import cimport as cimport_module
from pythoc.cimport import cimport

bindings = cimport(
    'caller.h', kind='header', lib='c', export=['caller_symbol'],
)

assert caller_symbol is bindings.caller_symbol
assert not hasattr(cimport_module, 'caller_symbol')
"""


@unittest.skipUnless(is_clang_backend_available(), 'requires libclang')
class TestCimportRelative(unittest.TestCase):
    def test_path_and_exports_are_relative_to_caller(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            caller = root / 'caller'
            caller.mkdir()
            program = caller / 'program.py'
            program.write_text(PROGRAM)
            (caller / 'caller.h').write_text('int caller_symbol(int x);\n')
            repo = Path(__file__).resolve().parents[2]
            env = {**os.environ, 'PYTHONPATH': str(repo)}
            subprocess.run([sys.executable, program], cwd=root, env=env,
                           check=True)


if __name__ == '__main__':
    unittest.main()
