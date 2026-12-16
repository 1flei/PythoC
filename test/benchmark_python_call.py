"""Run with python test/benchmark_python_call.py on Linux or macOS.

Compare fresh imports through the first result, then warmed calls. The C reference uses
METH_VARARGS + PyArg_ParseTuple. The pointer workload uses non-null,
NUL-free bytes accepted by both APIs. No timing thresholds in CI.
"""

import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import sysconfig
import tempfile
import time
import timeit


REFERENCE = r"""
#define PY_SSIZE_T_CLEAN
#include <Python.h>

static PyObject *add(PyObject *self, PyObject *args) {
    int a, b;
    if (!PyArg_ParseTuple(args, "ii", &a, &b)) return NULL;
    return PyLong_FromLong(a + b);
}

static PyObject *paths(PyObject *self, PyObject *args) {
    const char *a, *b, *c, *d, *e, *f, *g, *h;
    if (!PyArg_ParseTuple(args, "yyyyyyyy", &a, &b, &c, &d, &e, &f, &g, &h))
        return NULL;
    return PyLong_FromLong(a[0] + (h != NULL));
}

static PyMethodDef methods[] = {
    {"add", add, METH_VARARGS, NULL},
    {"paths", paths, METH_VARARGS, NULL},
    {NULL}
};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "reference", NULL, -1, methods
};
PyMODINIT_FUNC PyInit_reference(void) { return PyModule_Create(&module); }
"""


def measure(label, add, paths):
    def median(statement, expected, **scope):
        assert eval(statement, scope) == expected
        timer = timeit.Timer(statement, globals=scope)
        timer.timeit(10000)
        return statistics.median(timer.repeat(9, 300000)) * 1e9 / 300000

    integer = median('fn(20, 22)', 42, fn=add)
    large = median('fn(1000000, 22)', 1000022, fn=add)
    result = add(1000000, 22)
    reused = median('fn(x, x)', 2000044, fn=add, x=result)
    cast = median('int(fn(1000000, 22))', 1000022, fn=add)
    pointers = median('fn(x,x,x,x,x,x,x,x)', 98, fn=paths, x=b'abc')
    pointer_cast = median('int(fn(x,x,x,x,x,x,x,x))', 98, fn=paths, x=b'abc')
    print(f'{label:32s} {integer:10.1f} {large:12.1f} {reused:12.1f} '
          f'{cast:12.1f} {pointers:12.1f} {pointer_cast:12.1f}', flush=True)


def run():
    script = Path(__file__).resolve()
    env = os.environ.copy()
    env['PYTHONPATH'] = str(script.parents[1])
    for name in ('PC_NATIVE_MANIFEST', 'PYTHOC_NATIVE_MANIFEST'):
        env.pop(name, None)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work).resolve()
        env['PC_BUILD_DIR'] = str(root / 'objects')
        source = root / 'reference.c'
        source.write_text(REFERENCE)
        flags = ['-O3', '-shared', '-fPIC', '-I' + sysconfig.get_path('include')]
        if sys.platform == 'darwin':
            flags.extend(['-undefined', 'dynamic_lookup'])
        subprocess.run([*shlex.split(sysconfig.get_config_var('CC')), *flags,
                        source, '-o', root / 'reference.so'], check=True)
        subprocess.run([sys.executable, script, 'prepare'], cwd=root, env=env, check=True)
        print('Median milliseconds from import to first result with warm artifacts', flush=True)
        for mode in ('reference', 'direct', 'typed', 'installed'):
            if mode == 'installed':
                env['PC_NATIVE_MANIFEST'] = str(root / 'installed' / '_pythoc_manifest.json')
            samples = []
            for _ in range(5):
                output = subprocess.check_output(
                    [sys.executable, script, mode, 'startup'], cwd=root, env=env, text=True)
                samples.append(float(output.strip().splitlines()[-1]))
            print(f'{mode:32s} {statistics.median(samples):10.3f}', flush=True)
        env.pop('PC_NATIVE_MANIFEST')
        for mode in ('typed', 'installed'):
            if mode == 'installed':
                env['PC_NATIVE_MANIFEST'] = str(root / 'installed' / '_pythoc_manifest.json')
            subprocess.run([sys.executable, script, mode], cwd=root, env=env, check=True)


if __name__ == '__main__' and len(sys.argv) == 1:
    run()
elif __name__ == '__main__':
    mode = sys.argv[1]
    sys.path.insert(0, os.getcwd())
    start = time.perf_counter()
    if mode in ('reference', 'direct'):
        module = __import__(mode)
        result = module.add(20, 22)
        elapsed = time.perf_counter() - start
        assert type(result) is int and result == 42
        print(elapsed * 1000)
        sys.exit(0)
    from pythoc import compile, compile_to_python_extension, i8, i32, nullptr, ptr

    @compile
    def add(a: i32, b: i32) -> i32:
        return a + b

    @compile
    def paths(a: ptr[i8], b: ptr[i8], c: ptr[i8], d: ptr[i8],
              e: ptr[i8], f: ptr[i8], g: ptr[i8], h: ptr[i8] = nullptr) -> i32:
        return i32(a[0]) + i32(h != nullptr)

    if sys.argv[2:] == ['startup']:
        if mode == 'installed':
            assert add.is_fast_bound()
        result = add(20, 22)
        elapsed = time.perf_counter() - start
        from pythoc.builtin_entities.pc_literal import pc_literal
        assert type(result) is pc_literal and result == 42
        print(elapsed * 1000)
    elif mode == 'prepare':
        add(20, 22)  # build the callable runtime before measuring in new processes
        from pythoc.build import precompile_native_calls
        precompile_native_calls(add, paths, module_name='wrapped',
                                output_path='installed/wrapped')
        compile_to_python_extension(add, paths, module_name='direct', output_path='direct')
    else:
        from pythoc.builtin_entities.pc_literal import pc_literal
        if mode == 'typed':
            import direct
            import reference
            print(f'{"Median ns per call":32s} {"small int":>10s} {"large int":>12s} '
                  f'{"prior inputs":>12s} {"int(result)":>12s} {"8 pointers":>12s} {"int(paths)":>12s}')
            measure('C extension / PyArg_ParseTuple', reference.add, reference.paths)
            measure('PythoC standalone extension', direct.add, direct.paths)
        else:
            assert add.is_fast_bound() and paths.is_fast_bound()
        assert type(add(20, 22)) is pc_literal
        assert type(paths(*([b'abc'] * 8))) is pc_literal
        measure('@compile' if mode == 'typed' else '@compile precompiled', add, paths)
        assert add.is_fast_bound() and paths.is_fast_bound()
