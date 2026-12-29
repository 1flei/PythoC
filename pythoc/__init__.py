"""PythoC language and native build entry points."""

from ._version import __version__
from .build import (
    compile_to_dynamic_library,
    compile_to_executable,
    compile_to_python_extension,
    compile_to_static_library,
    export_c_headers,
    linklibrary,
)
from .builtin_entities import (
    array,
    assume,
    bf16,
    bool,
    char,
    const,
    consume,
    defer,
    enum,
    f16,
    f32,
    f64,
    f128,
    func,
    goto,
    goto_end,
    label,
    linear,
    move,
    nullptr,
    offsetof,
    ptr,
    pyconst,
    refine,
    refined,
    seq,
    simd,
    sizeof,
    static,
    struct,
    thread_local,
    typeof,
    union,
    unreachable,
    va_arg,
    va_end,
    va_start,
    void,
    volatile,
)
from .builtin_entities import get_builtin_entity as _get_builtin_entity
from .builtin_entities.instantiate import instantiate
from .builtin_entities.poly import poly
from .builtin_entities.types import _INTEGER_WIDTHS
from .config import config
from .decorators import compile, extern, extern_global, inline
from .decorators.alias import alias_global
from .effect import effect
from .session import CompileSession as _CompileSession
from .session import install_process_session as _install_process_session


def init() -> _CompileSession:
    """Install the active session as the process default and return it."""
    session = _CompileSession.active()
    if session is None:
        session = _CompileSession()
        session.activate()
    _install_process_session(session)
    return session


_LAZY_SUBMODULES = ('libc', 'std', 'meta', 'autosuffix')


def __getattr__(name):
    if name in _LAZY_SUBMODULES:
        import importlib

        return importlib.import_module('.' + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# All integer widths are available by name. Only common widths are included
# in the default language vocabulary.
_DEFAULT_INTEGER_WIDTHS = (8, 16, 32, 64, 128)
for _prefix in ('i', 'u'):
    for _width in _INTEGER_WIDTHS:
        _name = f'{_prefix}{_width}'
        globals()[_name] = _get_builtin_entity(_name)


__all__ = [
    *(f'{prefix}{width}' for prefix in ('i', 'u')
      for width in _DEFAULT_INTEGER_WIDTHS),
    # Types and storage
    'f16', 'bf16', 'f32', 'f64', 'f128', 'bool', 'void',
    'ptr', 'array', 'struct', 'union', 'enum', 'func', 'simd',
    'const', 'static', 'thread_local', 'volatile',
    # Declarations and compile-time behavior
    'compile', 'inline', 'extern', 'extern_global', 'alias_global',
    'sizeof', 'offsetof', 'typeof', 'char', 'nullptr', 'pyconst',
    'poly', 'instantiate', 'effect',
    # Ownership and constraints
    'linear', 'move', 'consume', 'refined', 'refine', 'assume',
    # Control flow and variadic arguments
    'seq', 'defer', 'label', 'goto', 'goto_end', 'unreachable',
    'va_start', 'va_arg', 'va_end',
]

# Provide a session for ordinary scripts and libraries at import time.
init()
