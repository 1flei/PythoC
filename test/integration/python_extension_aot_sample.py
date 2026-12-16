"""Check that the Python extension target stays separate from native AOT."""

import os
import subprocess
import sys

from pythoc import (
    alias_global, compile, compile_to_executable,
    i32, i64, i128, static,
)

from pythoc.build import precompile_native_calls


@compile
def add(a: i64, b: i64) -> i64:
    return a + b


@compile
def add_wide(a: i128, b: i128) -> i128:
    return a + b


@compile
def custom_abs(value: i32) -> i32:
    return 42

alias_global('abs', custom_abs)


@compile
class Storage:
    counter: static[i64] = 7


@compile
def update_counter(value: i64) -> i64:
    Storage.counter = value
    return Storage.counter


@compile
def main() -> i32:
    wide = i128(1) << 100
    return 0 if add(20, 22) == 42 and add_wide(wide, i128(42)) == wide + 42 else 1


def run_checks():
    if os.environ.get('PYTHOC_NATIVE_USE') == '1':
        if not add.is_fast_bound():
            raise SystemExit('installed adapter was not bound at import')
        if add(20, 22) != 42:
            raise SystemExit('installed adapter returned the wrong result')
        if not add_wide.is_fast_bound() or add_wide(1 << 100, 42) != (1 << 100) + 42:
            raise SystemExit('installed adapter failed to call the native wide-integer function')
        if not custom_abs.is_fast_bound() or custom_abs(-6) != 42:
            raise SystemExit('installed adapter did not call the PythoC abs')
        initial_counter = Storage.counter
        if not update_counter.is_fast_bound() or update_counter(20) != 20:
            raise SystemExit('installed adapter did not update its class static')
        if add(Storage.counter, 22) != 42:
            raise SystemExit('static argument was not read from the installed extension')
        if add(initial_counter, 22) != 29:
            raise SystemExit('previous class static read did not keep its value')
        return

    out_dir = os.path.join('build', 'python_ext_check')
    os.makedirs(out_dir, exist_ok=True)
    from pythoc.utils.link_utils import get_executable_extension
    exe = os.path.join(out_dir, 'add_exe' + get_executable_extension())
    # Exercise the Python call path first: the callable runtime and the
    # development adapter groups now exist in the output manager, and the
    # executable link below must still contain only user objects.
    if add(20, 22) != 42:
        raise SystemExit('development call returned the wrong result')

    # The executable link plan must stay free of pythoc's internal groups
    # (callable runtime, adapter entries) and of libpython: an executable
    # never links the Python runtime, on any platform.
    from pythoc.artifact.link_plan import LinkPlan
    import pythoc
    pythoc_dir = os.path.dirname(os.path.realpath(pythoc.__file__))
    plan = LinkPlan.from_all_groups()
    for obj in plan.obj_files:
        real = os.path.realpath(obj)
        if real.startswith(pythoc_dir + os.sep):
            raise SystemExit('executable plan contains internal object: ' + obj)
    for lib in plan.link_libraries:
        if 'python' in os.path.basename(lib).lower():
            raise SystemExit('executable plan links libpython: ' + lib)

    compile_to_executable(output_path=exe)
    if sys.platform == 'win32':
        ran = subprocess.run([exe], capture_output=True)
        if ran.returncode != 0:
            raise SystemExit(
                'native executable exited with ' + str(ran.returncode)
            )
    else:
        native_symbols = _symbols(exe)
        if any(
            name.startswith('PyInit_')
            or name.startswith('pythoc_pyadapter_')
            or name.endswith('$pffi')
            for name in native_symbols
        ):
            raise SystemExit(
                'native executable contains a Python adapter symbol'
            )
        if 'add' not in native_symbols:
            raise SystemExit('native executable is missing the kernel symbol')

    precompile_native_calls(
        add, add_wide, custom_abs, update_counter,
        output_path=os.path.join(out_dir, '_pythoc_native'),
        module_name='_pythoc_native',
    )
    print('AOT_OK')


def _symbols(path):
    result = subprocess.run(
        ['nm', path],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(result.stderr or result.stdout)
    names = set()
    for line in result.stdout.splitlines():
        parts = line.split()
        if parts:
            # Mach-O prefixes external symbols with an underscore.
            names.add(parts[-1].lstrip('_'))
    return names


if __name__ == '__main__':
    run_checks()
