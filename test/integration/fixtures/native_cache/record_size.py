import os
from pythoc import compile, i32, sizeof
from model import Record


@compile
def record_size() -> i32:
    return sizeof(Record)


assert record_size() == int(os.environ['EXPECTED'])
