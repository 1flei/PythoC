"""Compiled declarations for import-scope integration tests."""

from types import SimpleNamespace

from pythoc import compile, effect, i32, inline, ptr


@compile
def default_value() -> i32:
    return i32(7)


DefaultProvider = SimpleNamespace(value=default_value)
effect.default(import_provider=DefaultProvider, import_scalar=7)


@compile
def read_value() -> i32:
    return effect.import_provider.value()


@compile
class Reader:
    offset: i32

    def read(self: ptr['Reader']) -> i32:
        return self.offset + effect.import_provider.value()

    def read_twice(self: ptr['Reader']) -> i32:
        return Reader.read(self) + Reader.read(self)

    @inline
    def read_inline(self: ptr['Reader']) -> i32:
        return self.offset + effect.import_provider.value()


@compile
def via_method() -> i32:
    reader: Reader = (1,)
    return Reader.read(ptr(reader))


@compile
def via_nested_method() -> i32:
    reader: Reader = (1,)
    return Reader.read_twice(ptr(reader))


@compile
def via_inline_method() -> i32:
    reader: Reader = (1,)
    return Reader.read_inline(ptr(reader))


@compile(suffix='existing_hook_arena_compile')
def read_with_compile_suffix() -> i32:
    return effect.import_provider.value()


@compile
def read_scalar() -> i32:
    return i32(effect.import_scalar)


@compile
def yield_value():
    yield read_value()


@compile
def yield_method():
    reader: Reader = (1,)
    yield Reader.read(ptr(reader))
