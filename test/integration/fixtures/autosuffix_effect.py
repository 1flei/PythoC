"""Import target for effect specialization with an automatic compile suffix."""

from types import SimpleNamespace

from pythoc import compile, effect, i32


@compile
def identity(x: i32) -> i32:
    return x


effect.default(auto_transform=SimpleNamespace(apply=identity), auto_offset=7)


@compile(autosuffix=True)
def read() -> i32:
    return effect.auto_transform.apply(i32(effect.auto_offset))
