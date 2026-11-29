"""A native Vector specialization has one owner across Python call sites."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from pythoc import compile, i32, ptr
from pythoc.artifact import LinkPlan
from pythoc.std.vector import Vector


DirectVector = Vector(i32, 4)


def make_vector():
    return Vector(i32, 4)


FactoryVector = make_vector()


@compile
def sum_vector_sizes() -> i32:
    direct: DirectVector
    factory: FactoryVector
    DirectVector.init(ptr(direct))
    FactoryVector.init(ptr(factory))
    DirectVector.push_back(ptr(direct), i32(1))
    FactoryVector.push_back(ptr(factory), i32(2))
    count: i32 = i32(DirectVector.size(ptr(direct)) + FactoryVector.size(ptr(factory)))
    DirectVector.destroy(ptr(direct))
    FactoryVector.destroy(ptr(factory))
    return count


@unittest.skipUnless(shutil.which('cc'), 'requires a native C toolchain')
class VectorSpecializationOwnerTest(unittest.TestCase):
    def test_identical_specializations_link_from_one_definition_scope(self):
        roots = [sum_vector_sizes._binding.group_key]
        objects = LinkPlan.from_group_roots(roots, standalone=True).obj_files
        with tempfile.TemporaryDirectory(prefix='pc-vector-owner-') as directory:
            root = Path(directory)
            client = root / 'client.c'
            client.write_text('int sum_vector_sizes(void);\n'
                              'int main(void) { return sum_vector_sizes() != 2; }\n')
            binary = root / 'client'
            subprocess.run(['cc', client, *objects, '-o', binary], check=True)
            subprocess.run([binary], check=True)


if __name__ == '__main__':
    unittest.main()
