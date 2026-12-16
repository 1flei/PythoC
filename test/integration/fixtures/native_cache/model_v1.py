from pythoc import compile, i32


@compile
class Record:
    x: i32


OFFSET = 1


@compile
def add(a: i32, b: i32) -> i32:
    return a + b + OFFSET
