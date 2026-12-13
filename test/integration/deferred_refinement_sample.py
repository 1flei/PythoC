"""Isolated cold and AOT entry points for dynamic refinement factories."""

import subprocess
import sys
from pathlib import Path

from pythoc import assume, bool, compile, i32, inline, ptr, refine, typeof
from pythoc.build import compile_to_executable
from pythoc.build.output_manager import get_output_manager
from pythoc.python_call import ensure_callable_extension
from pythoc.std.refinement import nonnull


def ordered(T):
    @compile(suffix=T)
    def predicate(low: T, high: T) -> bool:
        return low < high

    return predicate


@inline
def modify(address):
    Ref = nonnull(typeof(address))
    proven = assume(address, Ref.predicate)
    proven[0] += 1
    for checked in refine(address, Ref.predicate):
        checked[0] += 1


@inline
def checked_range(low, high) -> i32:
    predicate = ordered(typeof(low))
    for bounds in refine(low, high, predicate):
        return bounds.high - bounds.low
    return 0


@compile
def main() -> i32:
    x: i32 = 10
    modify(ptr(x))
    return x + checked_range(i32(1), i32(4)) + checked_range(i32(4), i32(1))


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'aot':
        destination = Path('probe.exe' if sys.platform == 'win32' else 'probe').resolve()
        compile_to_executable(str(destination))
        assert subprocess.run([str(destination)], check=False).returncode == 15
        assert not any(Path('build/python_runtime').glob('_callable*'))
    else:
        if mode == 'bridge_only':
            group = get_output_manager().get_all_groups()[main._binding.group_key]
            ensure_callable_extension()
            assert not Path(group['obj_file']).exists()
        assert main() == 15
        assert main() == 15
