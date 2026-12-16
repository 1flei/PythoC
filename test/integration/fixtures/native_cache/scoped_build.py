from pathlib import Path
from pythoc import compile, config, i32, ptr, i8, nullptr
with config.override(build_dir=Path('host')):
    @compile
    def check(x: i32, name: ptr[i8] = nullptr) -> i32:
        return x + i32(name != nullptr)

with config.override(build_dir=Path('other.objects')):
    @compile(suffix='other')
    def typed(x: i32) -> i32:
        return x

from pythoc.builtin_entities.pc_literal import pc_literal
assert type(check(3)) is pc_literal
assert check(3) == 3 and check(3, None) == 3
assert check(name=b'abc', x=2) == 3
assert check.is_fast_bound()
assert Path('host/python_runtime').is_dir()
assert not Path('build').exists()
assert not Path('target').exists()
assert typed(4) == 4 and type(typed(4)) is pc_literal
assert Path('other.objects/sample.other.deps').exists()
