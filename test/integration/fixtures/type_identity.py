"""Probe type identities and short artifact paths in a fresh interpreter."""

import json
import sys
from types import SimpleNamespace

from pythoc import array, const, effect, f128, i32, i64, ptr, refined
from pythoc.build.artifact_identity import verify_artifact_identity
from pythoc.builtin_entities.struct import create_struct_type
from pythoc.std.mem import DefaultMem
from pythoc.std.refinement import in_range, nonnull, positive
from pythoc.std.vector import Vector
from pythoc.type_id import get_type_id


def main(mode):
    record = create_struct_type([ptr[i32]], ['value'])
    types = [
        i32, ptr[const[i32]], array[i32, 3], record, refined[i32, 'checked'],
        nonnull(ptr[i32]), positive(i32), in_range(i32, 0, 10), f128, Vector(i32),
    ]
    with effect(mem=SimpleNamespace(**vars(DefaultMem)), suffix='named_heap'):
        types.append(Vector(i32))
    assert get_type_id(types[-2]) != get_type_id(types[-1])
    opaque = refined[i32, lambda value: value > 0]
    suffix = ptr[i64] if mode == 'collision' else ptr[i32]
    verify_artifact_identity('./short.o', './short.so', scope=None, suffix=suffix,
                             effect_suffix=None)
    print(json.dumps([[get_type_id(t) for t in types], get_type_id(opaque)]))


if __name__ == '__main__':
    main(sys.argv[1])
