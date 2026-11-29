"""C and PythoC agree on SysV x86-64 aggregate arguments and results."""

from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest

from llvmlite import ir

from pythoc import compile, extern, f64, i32, i64, va_arg, va_end, va_start
from pythoc.artifact import LinkPlan
from pythoc.builtin_entities.base import BuiltinType


_NATIVE_SYSV = sys.platform.startswith('linux') and platform.machine() == 'x86_64'

if _NATIVE_SYSV:
    class _ExtendedIR(ir.Type):
        intrinsic_name = 'f80'
        null = '0xK00000000000000000000'

        def __str__(self):
            return 'x86_fp80'

    class ExtendedFloat(BuiltinType):
        _llvm_type = _ExtendedIR()
        _size_bytes = 16
        _is_float = True

        @classmethod
        def get_name(cls):
            return 'test_x87_float'

    @compile
    class Mixed:
        integral: i64
        fractional: f64

    @compile
    class Floats:
        first: f64
        second: f64

    @compile
    class Extended:
        value: ExtendedFloat

    @compile
    class Large:
        first: i64
        middle: i64
        last: i64

    @compile
    def pc_read_aggregates(mode: i32, *args) -> f64:
        ap = va_start()
        if mode == 1:
            for _ in range(5):
                va_arg(ap, i64)
        if mode == 2:
            for _ in range(8):
                va_arg(ap, f64)
        mixed: Mixed = va_arg(ap, Mixed)
        floats: Floats = va_arg(ap, Floats)
        large: Large = va_arg(ap, Large)
        tail_gp: i64 = va_arg(ap, i64)
        tail_sse: f64 = va_arg(ap, f64)
        va_end(ap)
        return f64(mixed.integral + large.first + large.middle + large.last + 2 * tail_gp) + (
            mixed.fractional + floats.first + 2.0 * floats.second + 4.0 * tail_sse)

    @extern(lib='')
    def c_read_aggregates(mode: i32, *args) -> f64:
        pass

    @compile
    def pc_send_aggregates(mode: i32, mixed: Mixed, floats: Floats, large: Large) -> f64:
        if mode == 1:
            return c_read_aggregates(
                mode, i64(1), i64(2), i64(3), i64(4), i64(5), mixed, floats, large, i64(6), 0.5)
        if mode == 2:
            return c_read_aggregates(mode, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
                                     mixed, floats, large, i64(6), 0.5)
        return c_read_aggregates(mode, mixed, floats, large, i64(6), 0.5)

    @compile
    def pc_return_extended(value: Extended) -> Extended:
        return value

    @compile
    def pc_read_extended(mode: i32, *args) -> Extended:
        ap = va_start()
        for _ in range(6):
            va_arg(ap, i64)
        value: Extended = va_arg(ap, Extended)
        va_end(ap)
        return value

    @extern(lib='')
    def c_read_extended(mode: i32, *args) -> Extended:
        pass

    @compile
    def pc_send_extended(value: Extended) -> Extended:
        return c_read_extended(0, i64(1), i64(2), i64(3), i64(4), i64(5), i64(6), value)


@unittest.skipUnless(_NATIVE_SYSV and shutil.which('cc'), 'requires native Linux x86-64 C')
class TestSysVAggregateABI(unittest.TestCase):
    def test_c_and_pythoc_use_the_same_native_abi(self):
        roots = [pc_read_aggregates, pc_send_aggregates,
                 pc_return_extended, pc_read_extended, pc_send_extended]
        objects = LinkPlan.from_compiled_symbols(roots).obj_files
        with tempfile.TemporaryDirectory(prefix='pc-sysv-aggregate-abi-') as tmp:
            directory = Path(tmp)
            source = directory / 'consumer.c'
            source.write_text('''\
#include <stdarg.h>
#include <stdint.h>

typedef struct { int64_t integral; double fractional; } Mixed;
typedef struct { double first, second; } Floats;
typedef struct { int64_t first, middle, last; } Large;
typedef struct { long double value; } Extended;

extern double pc_read_aggregates(int mode, ...);
extern double pc_send_aggregates(int mode, Mixed mixed, Floats floats, Large large);
extern Extended pc_return_extended(Extended value);
extern Extended pc_read_extended(int mode, ...);
extern Extended pc_send_extended(Extended value);

double c_read_aggregates(int mode, ...) {
    va_list ap;
    va_start(ap, mode);
    if (mode == 1)
        for (int i = 0; i < 5; ++i) (void)va_arg(ap, int64_t);
    if (mode == 2)
        for (int i = 0; i < 8; ++i) (void)va_arg(ap, double);
    Mixed mixed = va_arg(ap, Mixed);
    Floats floats = va_arg(ap, Floats);
    Large large = va_arg(ap, Large);
    int64_t tail_gp = va_arg(ap, int64_t);
    double tail_sse = va_arg(ap, double);
    va_end(ap);
    return mixed.integral + large.first + large.middle + large.last + 2 * tail_gp
           + mixed.fractional + floats.first + 2.0 * floats.second + 4.0 * tail_sse;
}

Extended c_read_extended(int mode, ...) {
    va_list ap;
    va_start(ap, mode);
    for (int i = 0; i < 6; ++i) (void)va_arg(ap, int64_t);
    Extended value = va_arg(ap, Extended);
    va_end(ap);
    return value;
}

int main(void) {
    Mixed mixed = {11, 0.25};
    Floats floats = {1.5, 3.5};
    Large large = {17, 23, 29};
    double expected = 102.75;
    if (pc_read_aggregates(0, mixed, floats, large, INT64_C(6), 0.5) != expected)
        return 1;
    if (pc_read_aggregates(1, INT64_C(1), INT64_C(2), INT64_C(3), INT64_C(4),
                           INT64_C(5), mixed, floats, large, INT64_C(6), 0.5) != expected)
        return 2;
    if (pc_read_aggregates(2, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
                           mixed, floats, large, INT64_C(6), 0.5) != expected)
        return 3;
    for (int mode = 0; mode < 3; ++mode)
        if (pc_send_aggregates(mode, mixed, floats, large) != expected)
            return 4 + mode;

    Extended value = {0x1.000000000000001p0L};
    if (pc_return_extended(value).value != value.value)
        return 7;
    if (pc_read_extended(0, INT64_C(1), INT64_C(2), INT64_C(3), INT64_C(4),
                         INT64_C(5), INT64_C(6), value).value != value.value)
        return 8;
    if (pc_send_extended(value).value != value.value)
        return 9;
    return 0;
}
''')
            output = directory / 'consumer'
            subprocess.run(['cc', '-std=c99', source, *objects, '-o', output], check=True)
            subprocess.run([output], check=True)


if __name__ == '__main__':
    unittest.main()
