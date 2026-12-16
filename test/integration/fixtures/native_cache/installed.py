import os
from pathlib import Path

from pythoc import compile, config, i32
from pythoc.build import precompile_native_calls
from pythoc.builtin_entities.pc_literal import pc_literal


@compile
def answer() -> i32:
    return 42


if 'PC_NATIVE_MANIFEST' not in os.environ:
    precompile_native_calls(answer, module_name='installed')
else:
    if 'EXPECT_FALLBACK' in os.environ:
        assert not answer.is_fast_bound()
        assert not (Path(config.build_dir) / 'python_runtime').exists()
    else:
        assert answer.is_fast_bound()
    result = answer()
    assert type(result) is pc_literal and result == 42
