"""Inline data for numeric pc_literal results, using CPython's public type API.

The first eight bytes belong to the scalar, the next eight hold its tag.
Both offsets are relative to our own allocation, never to a PyObject header.
The adapter and Python descriptors use the same tag table.
"""

from functools import lru_cache
import sys

# Tags are part of the Python adapter ABI. Zero selects ordinary Python storage.
NAMES = ('', 'i8', 'i16', 'i32', 'i64', 'u8', 'u16', 'u32', 'u64',
         'f32', 'f64', 'bool')
U64 = NAMES.index('u64')
F32 = NAMES.index('f32')
F64 = NAMES.index('f64')
BOOL = NAMES.index('bool')


def _make_base():
    if sys.implementation.name != 'cpython' or sys.version_info < (3, 12):
        return object

    import ctypes as c

    # PyType_Spec, PyType_Slot and PyMemberDef are public C API input
    # records. Only used once, before any compiled code is available.
    class Member(c.Structure):
        _fields_ = [('name', c.c_char_p), ('type', c.c_int), ('offset', c.c_ssize_t),
                    ('flags', c.c_int), ('doc', c.c_char_p)]

    class Slot(c.Structure):
        _fields_ = [('slot', c.c_int), ('pfunc', c.c_void_p)]

    class Spec(c.Structure):
        _fields_ = [('name', c.c_char_p), ('basicsize', c.c_int), ('itemsize', c.c_int),
                    ('flags', c.c_uint), ('slots', c.POINTER(Slot))]

    # Stable ABI values from typeslots.h and descrobject.h.
    Py_tp_members = 72
    Py_T_DOUBLE, Py_T_LONGLONG, Py_T_ULONGLONG = 4, 17, 18
    Py_READONLY, Py_RELATIVE_OFFSET = 1, 8
    Py_TPFLAGS_BASETYPE = 1 << 10
    readonly = Py_RELATIVE_OFFSET | Py_READONLY
    members = (Member * 5)(
        Member(b'_signed', Py_T_LONGLONG, 0, readonly),
        Member(b'_unsigned', Py_T_ULONGLONG, 0, readonly),
        Member(b'_double', Py_T_DOUBLE, 0, readonly),
        Member(b'_scalar_tag', Py_T_LONGLONG, 8, Py_RELATIVE_OFFSET),
        Member(),
    )
    slots = (Slot * 2)(Slot(Py_tp_members, c.cast(members, c.c_void_p)), Slot())
    spec = Spec(b'pythoc.builtin_entities._scalar_payload.ScalarPayload',
                -16, 0, Py_TPFLAGS_BASETYPE, slots)
    # Use a private function object so other ctypes clients keep their argtypes.
    create = c.pythonapi['PyType_FromSpec']
    create.argtypes = [c.POINTER(Spec)]
    create.restype = c.py_object
    return create(c.byref(spec))


ScalarPayload = _make_base()
HAS_INLINE = ScalarPayload is not object


@lru_cache(maxsize=1)
def pc_types():
    # The type module imports pc_literal while creating the builtins.
    from . import types
    return (None,) + tuple(getattr(types, name) for name in NAMES[1:])


def tag_for(pc_type):
    if HAS_INLINE:
        for tag, candidate in enumerate(pc_types()):
            if candidate is pc_type:
                return tag
    return 0
