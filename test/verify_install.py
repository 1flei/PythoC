"""Run with python -I to exercise the installed package outside the source tree."""

from importlib.metadata import version

from pythoc import __version__, compile, i32


@compile
def add(x: i32, y: i32) -> i32:
    return x + y


if __name__ == '__main__':
    assert version('pythoc') == __version__
    assert add(19, 23) == 42
    print(f'PythoC {__version__} compiled and ran a native function')
