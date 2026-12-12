"""An explicit ABI alias refers to a concrete compiled function."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from pythoc import alias_global, compile, extern, i32, ptr, void
from pythoc.artifact import LinkPlan


@compile
def python_binding() -> i32:
    return 31


alias_global('pc_native_symbol', python_binding)


@extern(name='pc_native_symbol', lib='')
def native_binding() -> i32:
    pass


@compile
def same_function_address() -> i32:
    return i32(ptr[void](native_binding) == ptr[void](python_binding))


def specialize(increment):
    @compile(suffix=(increment,))
    def specialize(value: i32) -> i32:
        return value + increment

    return specialize


specialized = specialize(7)
alias_global('pc_named_specialization', specialized)


@compile
def abs_binding(value: i32) -> i32:
    return 42

alias_global('abs', abs_binding)


@unittest.skipUnless(shutil.which('cc'), 'requires a native C toolchain')
class NativeSymbolNameTest(unittest.TestCase):
    def test_alias_points_to_one_concrete_specialization(self):
        self.assertEqual(specialized(35), 42)
        self.assertTrue(specialized._actual_func_name.startswith('specialize_'))

    @unittest.skipUnless(sys.platform.startswith('linux'), 'requires ELF symbol preemption')
    def test_python_call_binds_its_own_kernel(self):
        self.assertEqual(abs_binding(-6), 42)

    def test_explicit_name_is_callable_from_python_and_c(self):
        self.assertEqual(python_binding(), 31)
        self.assertEqual(same_function_address(), 1)
        objects = LinkPlan.from_compiled_symbols([python_binding, specialized]).obj_files
        with tempfile.TemporaryDirectory(prefix='pc-symbol-name-') as temporary:
            directory = Path(temporary)
            source = directory / 'client.c'
            source.write_text('''\
extern int pc_native_symbol(void), pc_named_specialization(int);
int main(void) { return pc_native_symbol() != 31 || pc_named_specialization(35) != 42; }
''')
            output = directory / 'client'
            subprocess.run(['cc', source, *objects, '-o', output], check=True)
            subprocess.run([output], check=True)


if __name__ == '__main__':
    unittest.main()
