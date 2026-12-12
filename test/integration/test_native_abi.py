"""The same physical signature is used by declarations, definitions and calls."""

import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from pythoc import array, compile, defer, extern, func, i32, i64, ptr, struct, void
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


def specialize_pair(T):
    @compile(suffix=(T,), native_abi=MS_PAIR)
    def specialize_pair(output: 'ptr[T]', value: 'ptr[T]') -> void:
        output[0] = value[0]

    return specialize_pair


@compile(suffix='explicit_native_abi')
def call_pair(callback: PairFunction, left: i64, right: i64) -> i32:
    value: Pair = (left, right)
    direct: Pair
    indirect: Pair
    reference_pair(ptr(direct), ptr(value))
    callback(ptr(indirect), ptr(value))
    return i32(direct[0] == indirect[0] and direct[1] == indirect[1])


Words = array[i32, 2]
WideWords = array[i32, 20]
ArrayABI = NativeABI()
ScoreCallback = ArrayABI(func[Words, i32, i32])


@compile(native_abi=ArrayABI)
def native_word_score(words: Words, extra: i32) -> i32:
    return 10 * words[0] + words[1] + extra


@extern(lib='', name='native_word_score', native_abi=ArrayABI)
def external_word_score(words: Words, extra: i32) -> i32:
    pass


@compile
def set_word(words: ptr[i32]) -> i32:
    words[0] = 8
    return 3


@compile(native_abi=ArrayABI)
def return_words(words: Words) -> Words:
    defer(set_word, words)
    return words


@compile
def forward_words_direct() -> i32:
    words: Words = (1, 2)
    return native_word_score(words, set_word(words))


@compile
def forward_words_extern() -> i32:
    words: Words = (1, 2)
    return external_word_score(words=words, extra=set_word(words))


@compile
def forward_words_callback(callback: ScoreCallback) -> i32:
    words: Words = (1, 2)
    return callback(*(words,), set_word(words))


@compile
def forward_words_indirect() -> i32:
    return forward_words_callback(native_word_score)


@compile
def call_with_returned_words() -> i32:
    words: Words = (1, 2)
    return native_word_score(return_words(words), 3)


@compile
def forward_selected_words(choice: i32) -> i32:
    left: Words = (1, 2)
    right: Words = (3, 4)
    both_places = native_word_score(left if choice else right, 0)
    mixed = native_word_score(left if choice else return_words(right), 0)
    set_word(left if choice else right)
    return 1000 * both_places + 10 * mixed + left[0]


@compile(native_abi=ArrayABI)
def record_word_score(words: Words, extra: i32, result: ptr[i32]) -> void:
    result[0] = native_word_score(words, extra)


@compile
def defer_with_words() -> i32:
    result: i32 = 0
    words: Words = (1, 2)
    if True:
        defer(record_word_score, words, set_word(words), ptr(result))
        words[0] = 9
    return result


@compile(native_abi=ArrayABI)
def native_wide_score(words: WideWords) -> i32:
    return words[0] + words[19]


@compile
def forward_wide_words() -> i32:
    words: WideWords = 0
    words[0] = 4
    words[19] = 5
    return native_wide_score(words)


class TestNativeABI(unittest.TestCase):
    def test_signature_identity_includes_abi(self):
        carriers = func[ptr[Pair], ptr[Pair], void]
        self.assertNotEqual(get_type_id(PairFunction), get_type_id(carriers))
        self.assertEqual(get_type_id(PairFunction), get_type_id(MS_PAIR(carriers)))

    def test_factory_specialization_keeps_native_abi(self):
        specialized = specialize_pair(Pair)
        self.assertIs(specialized._func_info.native_abi, MS_PAIR)
        self.assertIs(specialized._func_info.callable_pc_type._native_abi, MS_PAIR)

    def test_array_arguments_are_read_at_their_evaluation_point(self):
        self.assertEqual(forward_words_direct(), 15)
        self.assertEqual(forward_words_extern(), 15)
        self.assertEqual(forward_words_indirect(), 15)

    def test_array_result_is_read_before_defers(self):
        self.assertEqual(call_with_returned_words(), 15)

    def test_array_carrier_accepts_conditional_results(self):
        self.assertEqual(forward_selected_words(1), 12128)
        self.assertEqual(forward_selected_words(0), 34341)

    def test_defer_captures_array_arguments_at_registration(self):
        self.assertEqual(defer_with_words(), 15)

    def test_large_array_uses_the_explicit_value_carrier(self):
        self.assertEqual(forward_wide_words(), 9)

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
