"""Large value transfers remain memory copies on the native C ABI path."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import pythoc
from pythoc import array, compile, defer, i32, ptr, u8
from pythoc.artifact import LinkPlan
from pythoc.config import config

pythoc.init()


@compile
class Block:
    bytes: array[u8, 262144]


@compile
def copy_block(value: Block) -> Block:
    old: Block = value
    value.bytes[0] = 0
    old.bytes[262143] = 42
    return old


@compile
def set_first(place: ptr[Block], value: u8) -> i32:
    place[0].bytes[0] = value
    return 1


@compile
def first_with_offset(value: Block, offset: i32) -> i32:
    return i32(value.bytes[0]) + offset


@compile
def copy_before_defer(place: ptr[Block]) -> Block:
    defer(set_first, place, u8(77))
    return place[0]


@compile
def check_evaluation_order(place: ptr[Block]) -> i32:
    before = first_with_offset(place[0], set_first(place, u8(99)))
    saved = copy_before_defer(place)
    if before != 8 or saved.bytes[0] != 99 or place[0].bytes[0] != 77:
        return 1
    return 0


class IndirectAggregateStorageTest(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith('linux') and shutil.which('cc'),
                         'requires a native C compiler')
    def test_copy_keeps_a_snapshot_across_a_value_argument_and_return(self):
        with tempfile.TemporaryDirectory() as temporary, config.override(opt_level=0):
            directory = Path(temporary)
            plan = LinkPlan.from_group_roots(
                (copy_block._binding.group_key, check_evaluation_order._binding.group_key),
                standalone=True,
            )
            source = directory / 'client.c'
            source.write_text('''\
struct Block { unsigned char bytes[262144]; };
struct Block copy_block(struct Block);
int check_evaluation_order(struct Block *);
int main(void) {
    static struct Block value = {{7}};
    struct Block result = copy_block(value);
    return value.bytes[0] != 7 || result.bytes[0] != 7 ||
           result.bytes[262143] != 42 || check_evaluation_order(&value);
}
''')
            output = directory / 'client'
            subprocess.run(['cc', source, *plan.obj_files, '-o', output], check=True)
            subprocess.run([output], check=True)


if __name__ == '__main__':
    unittest.main()
