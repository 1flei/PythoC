"""The same physical signature is used by declarations, definitions and calls."""

import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from pythoc import compile, extern, func, i32, i64, param, ptr, struct, void
from pythoc.artifact import LinkPlan
from pythoc.artifact.native_abi import NativeABI
from pythoc.type_id import get_type_id


Pair = struct[i64, i64]
MS_PAIR = NativeABI('win64cc', parameters=((0, ('sret',), 8),))
PairFunction = MS_PAIR(func[ptr[Pair], ptr[Pair], void])


@extern(lib='', native_abi=MS_PAIR)
def reference_pair(output: ptr[Pair], value: ptr[Pair]) -> void:
    pass


@compile(native_abi=MS_PAIR)
def generated_pair(output: ptr[Pair], value: ptr[Pair]) -> void:
    output[0][0] = value[0][0] + 7
    output[0][1] = value[0][1] - 1


@compile(native_abi=MS_PAIR)
def specialize_pair(T: param, output: 'ptr[T]', value: 'ptr[T]') -> void:
    output[0] = value[0]


@compile(suffix='explicit_native_abi')
def call_pair(callback: PairFunction, left: i64, right: i64) -> i32:
    value: Pair = (left, right)
    direct: Pair
    indirect: Pair
    reference_pair(ptr(direct), ptr(value))
    callback(ptr(indirect), ptr(value))
    return i32(direct[0] == indirect[0] and direct[1] == indirect[1])


class TestNativeABI(unittest.TestCase):
    def test_signature_identity_includes_abi(self):
        carriers = func[ptr[Pair], ptr[Pair], void]
        self.assertNotEqual(get_type_id(PairFunction), get_type_id(carriers))
        self.assertEqual(get_type_id(PairFunction), get_type_id(MS_PAIR(carriers)))

    def test_parametric_specialization_keeps_native_abi(self):
        specialized = specialize_pair._factory_func(Pair)
        self.assertIs(specialized._func_info.native_abi, MS_PAIR)
        self.assertIs(specialized._func_info.callable_pc_type._native_abi, MS_PAIR)

    @unittest.skipUnless(sys.platform.startswith('linux') and platform.machine() == 'x86_64'
                         and shutil.which('cc'), 'requires C with x86-64 ms_abi')
    def test_c_and_pythoc_use_explicit_signature_in_both_directions(self):
        objects = LinkPlan.from_compiled_symbols([call_pair, generated_pair]).obj_files
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / 'consumer.c'
            source.write_text('''\
typedef struct { long long left, right; } Pair;
typedef Pair (__attribute__((ms_abi)) *Callback)(Pair);
extern Pair __attribute__((ms_abi)) generated_pair(Pair value);
extern int call_pair_explicit_native_abi(Callback, long long, long long);
Pair __attribute__((ms_abi)) reference_pair(Pair value) {
    return (Pair){value.left + 7, value.right - 1};
}
int main(void) {
    Pair answer = generated_pair((Pair){10, 20});
    return answer.left != 17 || answer.right != 19 ||
        !call_pair_explicit_native_abi(generated_pair, 23, 41);
}
''')
            output = directory / 'consumer'
            subprocess.run(['cc', source, *objects, '-o', output], check=True)
            subprocess.run([output], check=True)


if __name__ == '__main__':
    unittest.main()
