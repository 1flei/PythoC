"""
Integration test for C ABI varargs with actual runtime execution.

Tests:
1. pythoc @compile function calls another pythoc varargs function (IR-level call)
2. C code calls pythoc varargs function via function pointer
3. Multiple types: i32, i64, f64, ptr[i8], mixed

This validates that the LLVM va_arg instruction (patched into llvmlite)
generates correct platform-specific ABI code for all common types.
"""

import os
import shlex
import sys
import unittest
import ctypes
import tempfile
import subprocess

sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ),
)

from pythoc import (
    compile, extern, inline, i32, i64, f32, f64, u8, u64, ptr, i8, void, struct,
    va_start, va_arg, va_end,
)
from pythoc.build import flush_all_pending_outputs
from pythoc.libc.stdio import printf
from pythoc.native_executor import get_multi_so_executor


# ============================================================================
# Part 1: pythoc varargs functions (callee)
# ============================================================================

@compile
def va_sum_three_i32(count: i32, *args) -> i32:
    """Sum three i32 varargs."""
    ap = va_start()
    a: i32 = va_arg(ap, i32)
    b: i32 = va_arg(ap, i32)
    c: i32 = va_arg(ap, i32)
    va_end(ap)
    return a + b + c


@compile
def va_first_i32(dummy: i32, *args) -> i32:
    """Read one i32 vararg."""
    ap = va_start()
    val: i32 = va_arg(ap, i32)
    va_end(ap)
    return val


@compile
def va_sum_two_i64(dummy: i32, *args) -> i64:
    """Sum two i64 varargs."""
    ap = va_start()
    a: i64 = va_arg(ap, i64)
    b: i64 = va_arg(ap, i64)
    va_end(ap)
    return a + b


@compile
def va_sum_two_f64(dummy: i32, *args) -> f64:
    """Sum two f64 varargs."""
    ap = va_start()
    a: f64 = va_arg(ap, f64)
    b: f64 = va_arg(ap, f64)
    va_end(ap)
    return a + b


@compile
def va_mixed_i32_f64(dummy: i32, *args) -> f64:
    """Read i32 then f64, return their sum as f64."""
    ap = va_start()
    a: i32 = va_arg(ap, i32)
    b: f64 = va_arg(ap, f64)
    va_end(ap)
    return f64(a) + b


@compile
def va_read_ptr(dummy: i32, *args) -> ptr[i8]:
    """Read a ptr[i8] vararg."""
    ap = va_start()
    p: ptr[i8] = va_arg(ap, ptr[i8])
    va_end(ap)
    return p


@compile
def va_many_i32(dummy: i32, *args) -> i32:
    """Sum 8 i32 varargs (exceeds register window on x86_64)."""
    ap = va_start()
    s: i32 = va_arg(ap, i32)
    s = s + va_arg(ap, i32)
    s = s + va_arg(ap, i32)
    s = s + va_arg(ap, i32)
    s = s + va_arg(ap, i32)
    s = s + va_arg(ap, i32)
    s = s + va_arg(ap, i32)
    s = s + va_arg(ap, i32)
    va_end(ap)
    return s


@compile(suffix="va_read_extra")
def va_read_f32_promoted(dummy: i32, *args) -> f32:
    """Read an f32 vararg following C default argument promotion.

    C promotes float varargs to double, so the callee must read f64 and
    narrow back to f32.
    """
    ap = va_start()
    v: f64 = va_arg(ap, f64)
    va_end(ap)
    return f32(v)


StructPairI64 = struct[i64, i64]
StructPairF64 = struct[f64, f64]
StructTripleI64 = struct[i64, i64, i64]


@compile(suffix="va_read_extra")
def va_read_struct_pair(dummy: i32, *args) -> i64:
    """Read a struct[i64, i64] vararg passed by value."""
    ap = va_start()
    s: StructPairI64 = va_arg(ap, StructPairI64)
    tail: i64 = va_arg(ap, i64)
    va_end(ap)
    return s[0] + s[1] + tail


@compile(suffix="va_read_extra")
def va_read_aggregate_carriers(dummy: i32, *args) -> i64:
    ap = va_start()
    fp: StructPairF64 = va_arg(ap, StructPairF64)
    large: StructTripleI64 = va_arg(ap, StructTripleI64)
    tail: i64 = va_arg(ap, i64)
    va_end(ap)
    return i64(fp[0] + fp[1]) + large[0] + large[1] + large[2] + tail


# ============================================================================
# Part 2: pythoc caller wrappers (compile-time IR-level calls)
# ============================================================================

@inline
def forward_varargs(callee, *args):
    return callee(0, *args)


@compile
def forward_integer(n: i32) -> i32:
    return forward_varargs(va_first_i32, n)


@compile
def forward_wide(a: i64, b: i64) -> i64:
    return forward_varargs(va_sum_two_i64, a, b)


@compile
def forward_double(a: f64, b: f64) -> f64:
    return forward_varargs(va_sum_two_f64, a, b)


@compile
def forward_pointer() -> i32:
    byte: i8 = 0
    address = ptr(byte)
    return i32(forward_varargs(va_read_ptr, address) == address)


@compile
def forward_promoted(n: u8, x: f32) -> f64:
    return forward_varargs(va_mixed_i32_f64, n, x)


@compile
def test_call_sum_three_i32() -> i32:
    return va_sum_three_i32(i32(3), i32(10), i32(20), i32(30))


@compile
def test_call_first_i32() -> i32:
    return va_first_i32(i32(0), i32(42))


@compile
def test_call_sum_two_i64() -> i64:
    return va_sum_two_i64(i32(0), i64(100000), i64(200000))


@compile
def test_call_sum_two_f64() -> f64:
    return va_sum_two_f64(i32(0), f64(1.5), f64(2.5))


@compile
def test_call_mixed_i32_f64() -> f64:
    return va_mixed_i32_f64(i32(0), i32(10), f64(3.14))


@compile
def test_call_many_i32() -> i32:
    return va_many_i32(
        i32(0),
        i32(1), i32(2), i32(3), i32(4),
        i32(5), i32(6), i32(7), i32(8),
    )


@compile(suffix="va_read_extra")
def test_call_read_ptr() -> i32:
    """Call va_read_ptr; sum the first two chars of the returned string."""
    p: ptr[i8] = va_read_ptr(i32(0), "hello")
    # 'h' + 'e' = 104 + 101
    return i32(p[0]) + i32(p[1])


@compile(suffix="va_read_extra")
def test_call_read_f32_from_f32() -> f32:
    return va_read_f32_promoted(i32(0), f32(2.5))


@compile(suffix="va_read_extra")
def test_call_read_f32_from_f64() -> f32:
    return va_read_f32_promoted(i32(0), f64(2.5))


@compile(suffix="va_read_extra")
def test_call_read_struct_pair() -> i64:
    p: StructPairI64 = StructPairI64()
    p[0] = 30
    p[1] = 12
    return va_read_struct_pair(i32(0), p, i64(5))


@compile(suffix="va_read_extra")
def call_read_aggregate_carriers() -> i64:
    fp: StructPairF64 = (1.5, 6.5)
    large: StructTripleI64 = (13, 21, 34)
    return va_read_aggregate_carriers(0, fp, large, i64(55))


# ============================================================================
# Part 3: C source that calls pythoc varargs functions
# ============================================================================

C_SOURCE = r"""
#include <stdint.h>
#include <stdarg.h>
#include <math.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

typedef int32_t (*sum3_i32_fn)(int32_t, ...);
typedef int32_t (*first_i32_fn)(int32_t, ...);
typedef int64_t (*sum2_i64_fn)(int32_t, ...);
typedef double  (*sum2_f64_fn)(int32_t, ...);
typedef double  (*mixed_fn)(int32_t, ...);
typedef int32_t (*many_i32_fn)(int32_t, ...);
typedef char*   (*read_ptr_fn)(int32_t, ...);

EXPORT int32_t c_call_sum3_i32(sum3_i32_fn fn) {
    return fn(3, 10, 20, 30);
}

EXPORT int32_t c_call_first_i32(first_i32_fn fn) {
    return fn(0, 42);
}

EXPORT int64_t c_call_sum2_i64(sum2_i64_fn fn) {
    return fn(0, (int64_t)100000, (int64_t)200000);
}

EXPORT double c_call_sum2_f64(sum2_f64_fn fn) {
    return fn(0, 1.5, 2.5);
}

EXPORT double c_call_mixed(mixed_fn fn) {
    return fn(0, 10, 3.14);
}

EXPORT int32_t c_call_many_i32(many_i32_fn fn) {
    return fn(0, 1, 2, 3, 4, 5, 6, 7, 8);
}

EXPORT const char* c_call_read_ptr(read_ptr_fn fn) {
    return fn(0, "cside");
}

/* C sanity check */
EXPORT int32_t c_sum3(int32_t count, ...) {
    va_list ap;
    va_start(ap, count);
    int32_t a = va_arg(ap, int32_t);
    int32_t b = va_arg(ap, int32_t);
    int32_t c = va_arg(ap, int32_t);
    va_end(ap);
    return a + b + c;
}
"""

_c_lib = None
_c_dll_path = None


def _compile_c_library():
    global _c_lib, _c_dll_path
    if _c_dll_path is not None:
        return _c_dll_path

    from pythoc.utils.cc_utils import compile_c_to_object
    from pythoc.utils.link_utils import (
        get_shared_lib_extension, find_available_linker, get_platform_link_flags,
    )

    build_dir = os.path.join(tempfile.gettempdir(), "pythoc_test_va_arg")
    os.makedirs(build_dir, exist_ok=True)

    c_file = os.path.join(build_dir, "test_va_helper.c")
    with open(c_file, "w") as f:
        f.write(C_SOURCE)

    obj_file = os.path.join(build_dir, "test_va_helper.o")
    compile_c_to_object(c_file, output_path=obj_file)

    ext = get_shared_lib_extension()
    dll_file = os.path.join(build_dir, f"test_va_helper{ext}")

    linker = find_available_linker()
    linker_cmd = shlex.split(linker)
    platform_flags = get_platform_link_flags(shared=True, linker=linker)
    cmd = (
        linker_cmd + platform_flags
        + [os.path.abspath(obj_file), "-o", os.path.abspath(dll_file)]
    )
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL,
    )
    if result.returncode != 0:
        raise RuntimeError(f"C library linking failed:\n{result.stderr}\ncmd={cmd}")

    _c_dll_path = dll_file
    return dll_file


def _get_c_library():
    global _c_lib
    if _c_lib is None:
        _compile_c_library()
        _c_lib = ctypes.CDLL(_c_dll_path)
    return _c_lib


def _get_pythoc_func_ptr(pc_func):
    from pythoc.native_executor import get_multi_so_executor
    executor = get_multi_so_executor()
    executor.execute_function(pc_func)
    so_file = pc_func._so_file
    lib = executor.loaded_libs[so_file]
    func_name = pc_func._actual_func_name
    native_func = getattr(lib, func_name)
    if hasattr(native_func, "_address"):
        return native_func._address
    return ctypes.cast(native_func, ctypes.c_void_p).value


# ============================================================================
# Tests: pythoc @compile -> pythoc varargs (IR-level call, no ctypes involved)
# ============================================================================

class TestPythonExternVarargs(unittest.TestCase):
    def test_small_integer_and_float_are_promoted_before_native_call(self):
        get_multi_so_executor().execute_function(va_mixed_i32_f64)

        @extern(lib=va_mixed_i32_f64._so_file,
                name=va_mixed_i32_f64._actual_func_name)
        def mixed(dummy: i32, *args) -> f64:
            pass

        self.assertEqual(mixed(0, u8(255), f32(1.25)), 256.25)
        self.assertEqual(mixed(0, 42, 1.25), 43.25)

    def test_wide_integer_keeps_all_bits_in_native_varargs(self):
        get_multi_so_executor().execute_function(va_sum_two_i64)

        @extern(lib=va_sum_two_i64._so_file,
                name=va_sum_two_i64._actual_func_name)
        def sum_wide(dummy: i32, *args) -> i64:
            pass

        self.assertEqual(sum_wide(0, u64(4294967297), u64(3)), 4294967300)


class TestVaArgPythocCallsPythoc(unittest.TestCase):
    """pythoc @compile wrapper calls another @compile varargs function."""

    def test_inline_forwarding_applies_default_promotions(self):
        self.assertEqual(forward_promoted(255, 1.25), 256.25)

    def test_inline_forwarding_reads_integer_value(self):
        self.assertEqual(forward_integer(37), 37)

    def test_inline_forwarding_preserves_wide_values(self):
        self.assertEqual(forward_wide(1 << 40, -7), (1 << 40) - 7)

    def test_inline_forwarding_preserves_doubles(self):
        self.assertEqual(forward_double(3.25, -1.5), 1.75)

    def test_inline_forwarding_preserves_pointer_identity(self):
        self.assertEqual(forward_pointer(), 1)

    def test_sum_three_i32(self):
        self.assertEqual(test_call_sum_three_i32(), 60)

    def test_first_i32(self):
        self.assertEqual(test_call_first_i32(), 42)

    def test_sum_two_i64(self):
        self.assertEqual(test_call_sum_two_i64(), 300000)

    def test_sum_two_f64(self):
        self.assertAlmostEqual(test_call_sum_two_f64(), 4.0, places=10)

    def test_mixed_i32_f64(self):
        self.assertAlmostEqual(test_call_mixed_i32_f64(), 13.14, places=10)

    def test_many_i32_exceeds_registers(self):
        """8 i32 varargs: first 5 in registers, rest on stack (x86_64 SysV)."""
        self.assertEqual(test_call_many_i32(), 36)  # 1+2+3+4+5+6+7+8

    def test_read_ptr(self):
        """ptr[i8] vararg round-trips; 'h' + 'e' = 205."""
        self.assertEqual(test_call_read_ptr(), 205)

    def test_read_f32_from_f32(self):
        """f32 caller arg is promoted to f64 (C default argument promotion)."""
        self.assertAlmostEqual(test_call_read_f32_from_f32(), 2.5, places=5)

    def test_read_f32_from_f64(self):
        self.assertAlmostEqual(test_call_read_f32_from_f64(), 2.5, places=5)

    def test_read_struct_pair(self):
        """struct[i64, i64] passed by value through varargs."""
        self.assertEqual(test_call_read_struct_pair(), 47)

    def test_read_float_pair_and_large_record_before_scalar_tail(self):
        self.assertEqual(call_read_aggregate_carriers(), 131)


# ============================================================================
# Tests: C -> pythoc varargs (via function pointer)
# ============================================================================

class TestVaArgCCallsPythoc(unittest.TestCase):
    """C code calls pythoc varargs functions via function pointer."""

    @classmethod
    def setUpClass(cls):
        cls.c_lib = _get_c_library()

    def test_c_sanity(self):
        self.c_lib.c_sum3.argtypes = [ctypes.c_int32]
        self.c_lib.c_sum3.restype = ctypes.c_int32
        self.assertEqual(self.c_lib.c_sum3(3, 10, 20, 30), 60)

    def test_c_calls_sum3_i32(self):
        fn_ptr = _get_pythoc_func_ptr(va_sum_three_i32)
        self.c_lib.c_call_sum3_i32.argtypes = [ctypes.c_void_p]
        self.c_lib.c_call_sum3_i32.restype = ctypes.c_int32
        self.assertEqual(self.c_lib.c_call_sum3_i32(fn_ptr), 60)

    def test_c_calls_first_i32(self):
        fn_ptr = _get_pythoc_func_ptr(va_first_i32)
        self.c_lib.c_call_first_i32.argtypes = [ctypes.c_void_p]
        self.c_lib.c_call_first_i32.restype = ctypes.c_int32
        self.assertEqual(self.c_lib.c_call_first_i32(fn_ptr), 42)

    def test_c_calls_sum2_i64(self):
        fn_ptr = _get_pythoc_func_ptr(va_sum_two_i64)
        self.c_lib.c_call_sum2_i64.argtypes = [ctypes.c_void_p]
        self.c_lib.c_call_sum2_i64.restype = ctypes.c_int64
        self.assertEqual(self.c_lib.c_call_sum2_i64(fn_ptr), 300000)

    def test_c_calls_sum2_f64(self):
        fn_ptr = _get_pythoc_func_ptr(va_sum_two_f64)
        self.c_lib.c_call_sum2_f64.argtypes = [ctypes.c_void_p]
        self.c_lib.c_call_sum2_f64.restype = ctypes.c_double
        self.assertAlmostEqual(self.c_lib.c_call_sum2_f64(fn_ptr), 4.0, places=10)

    def test_c_calls_mixed(self):
        fn_ptr = _get_pythoc_func_ptr(va_mixed_i32_f64)
        self.c_lib.c_call_mixed.argtypes = [ctypes.c_void_p]
        self.c_lib.c_call_mixed.restype = ctypes.c_double
        self.assertAlmostEqual(self.c_lib.c_call_mixed(fn_ptr), 13.14, places=10)

    def test_c_calls_many_i32(self):
        fn_ptr = _get_pythoc_func_ptr(va_many_i32)
        self.c_lib.c_call_many_i32.argtypes = [ctypes.c_void_p]
        self.c_lib.c_call_many_i32.restype = ctypes.c_int32
        self.assertEqual(self.c_lib.c_call_many_i32(fn_ptr), 36)

    def test_c_calls_read_ptr(self):
        fn_ptr = _get_pythoc_func_ptr(va_read_ptr)
        self.c_lib.c_call_read_ptr.argtypes = [ctypes.c_void_p]
        self.c_lib.c_call_read_ptr.restype = ctypes.c_char_p
        self.assertEqual(self.c_lib.c_call_read_ptr(fn_ptr), b"cside")


if __name__ == "__main__":
    print("=== C ABI varargs runtime tests ===\n")
    unittest.main(verbosity=2)
