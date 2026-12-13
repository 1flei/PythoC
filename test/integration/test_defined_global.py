"""A native C client can use PythoC-defined data without an adapter."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from llvmlite import binding, ir

import pythoc
from pythoc import (
    alias_global, array, compile, extern_global, func, i8, i32, ptr, static,
    struct, thread_local, u8, u32, u64, union, void,
)
from pythoc.builtin_entities.pc_literal import pc_literal
from pythoc.artifact import LinkPlan
from pythoc.artifact.native_directives import indirect_function
from pythoc.build import flush_all_pending_outputs
from pythoc.decorators.class_statics import _StaticMember
from pythoc.logger import logger
from pythoc.session import CompileSession
from pythoc.utils.cc_utils import compile_c_to_object
from pythoc.utils.link_utils import link_files

pythoc.init()


@compile
class UnionField:
    tag: u8
    count: i32


@union
class UnionSeed:
    small: UnionField
    bytes: array[u8, 16]


@compile
class RelocatedField:
    tag: u8
    element: ptr[i32]
    count: i32


@compile
class RelocatedArray:
    entries: array[RelocatedField, 2]


@compile
class ByteFields:
    numbers: array[u8, 3]
    text: array[u8, 3]


@union
class RelocatedUnion:
    entry: RelocatedField
    bytes: array[u8, 32]


@union(abi_alignment=128)
class AlignedRelocation:
    address: ptr[i32]


@compile
class NativeData:
    pc_defined_counter: static[i32] = _StaticMember(37, alignment=32)
    pc_defined_array: static[array[i32, 3]] = (2, 5, 9)
    pc_defined_zero: static[i32]
    pc_counter_address: static[ptr[i32]] = lambda: ptr(NativeData.pc_defined_counter)
    pc_array_element: static[ptr[i32]] = lambda: ptr(NativeData.pc_defined_array[2])
    pc_address_as_word: static[u64] = lambda: u64(
        ptr[i32](ptr(NativeData.pc_defined_array)) + 1)
    pc_aligned_relocation: static[AlignedRelocation] = lambda: {
        'address': ptr(NativeData.pc_defined_counter),
    }
    pc_union_seed: static[UnionSeed] = {'small': (9, -17)}
    pc_relocated_union: static[RelocatedUnion] = lambda: {
        'entry': (13, ptr[i32](ptr[i8](ptr(NativeData.pc_defined_array)) + 8), -21),
    }
    pc_relocated_array: static[RelocatedArray] = lambda: (
        ((13, ptr(NativeData.pc_defined_counter), -21),),
    )
    pc_byte_fields: static[ByteFields] = lambda: ((257, -1), "\u00e9")


for member in (
    'pc_defined_counter', 'pc_defined_array', 'pc_defined_zero',
    'pc_counter_address', 'pc_array_element', 'pc_aligned_relocation',
    'pc_union_seed', 'pc_relocated_union', 'pc_address_as_word',
):
    alias_global(member, getattr(NativeData, member))

legacy_counter = alias_global('pc_legacy_counter', NativeData.pc_defined_counter, linkage='weak')
counter_definition = NativeData.pc_defined_counter


@compile
class LazyRelocation:
    target: static[i32] = 23
    address: static[ptr[i32]] = lambda: ptr(LazyRelocation.target)


@compile
def read_local_relocation() -> i32:
    values: static[array[i32, 2]] = (5, 19)
    address: static[u64] = u64(ptr[i32](ptr(values)) + 1)
    self_address: static[ptr[void]] = ptr[void](ptr(self_address))
    if self_address != ptr[void](ptr(self_address)):
        return -1
    if u32(u64(ptr(values[1]))) - u32(u64(ptr(values[0]))) != 4:
        return -2
    return ptr[i32](address)[0] + LazyRelocation.address[0]


if sys.platform.startswith('linux'):
    @compile(linkage='internal')
    class SectionEntries:
        pc_entry_first: static[i32] = _StaticMember(17, section='pc_test_entries', used=True)
        pc_entry_second: static[i32] = _StaticMember(23, section='pc_test_entries', used=True)


@compile
class ArgumentRecord:
    tag: u8
    value: i32


@compile
class NestedRecord:
    fields: ArgumentRecord


@compile
class RuntimeCounter:
    value: static[i32] = 7
    record: static[ArgumentRecord] = (1, 7)
    nested: static[NestedRecord] = ((2, 10),)
    per_thread: thread_local[i32] = 91


@union
class PythonOnly:
    value: static[i32] = 13


@compile
class NativeShared:
    value: static[i32] = 5


@compile
def read_shared_counter() -> i32:
    return NativeShared.value


@compile(suffix='increment_shared_counter')
def increment_shared_counter() -> i32:
    NativeShared.value += 1
    return NativeShared.value


alias_global('pc_increment_shared', increment_shared_counter)


@compile(suffix='write_runtime_counter')
def write_runtime_counter(value: i32) -> i32:
    RuntimeCounter.value = value
    RuntimeCounter.record.value = value
    RuntimeCounter.nested.fields.value = value
    return RuntimeCounter.value


@compile
def write_thread_local_counter(value: i32) -> i32:
    RuntimeCounter.per_thread = value
    return RuntimeCounter.per_thread


@compile
def argument_value(value: i32 = 0) -> i32:
    return value


@compile
def argument_record(record: ArgumentRecord) -> i32:
    return i32(record.tag) + record.value


@compile
def return_record() -> ArgumentRecord:
    return RuntimeCounter.record


@compile
def argument_union(value: UnionSeed) -> i32:
    return i32(value.small.tag) + value.small.count


@compile(suffix='v2')
class Specialized:
    marker: static[i32] = 28


alias_global('abi_v2.marker', Specialized.marker)


@compile
def defined_global_read() -> i32:
    if ptr(legacy_counter) != ptr(NativeData.pc_defined_counter):
        return -1
    return NativeData.pc_defined_counter


@compile
def captured_counter() -> i32:
    return counter_definition


@compile
def defined_array_read() -> i32:
    return NativeData.pc_defined_array[1]


@compile
def defined_union_read() -> i32:
    return NativeData.pc_union_seed.small.count


@compile
def defined_relocated_union_read() -> i32:
    return NativeData.pc_relocated_union.entry.element[0]


@compile
def defined_aligned_relocation_read() -> i32:
    return NativeData.pc_aligned_relocation.address[0]


@compile
def defined_nested_relocation_read() -> i32:
    return (NativeData.pc_relocated_array.entries[0].element[0]
            + NativeData.pc_relocated_array.entries[0].count
            + i32(NativeData.pc_relocated_array.entries[1].tag))


@compile
def byte_fields_match(value: ptr[ByteFields]) -> i32:
    return i32(
        value.numbers[0] == 1
        and value.numbers[1] == 255
        and value.numbers[2] == 0
        and value.text[0] == 195
        and value.text[1] == 169
        and value.text[2] == 0
    )


@compile
def defined_byte_fields_match() -> i32:
    local: static[ByteFields] = ((257, -1), "\u00e9")
    return byte_fields_match(ptr(NativeData.pc_byte_fields)) + byte_fields_match(ptr(local))


@compile
def runtime_union_initializer(count: i32) -> i32:
    value: UnionSeed = {'small': (u8(3), count)}
    return value.small.count + i32(value.small.tag)


@unittest.skipUnless(shutil.which('cc'), 'requires a native C toolchain')
class DefinedGlobalTest(unittest.TestCase):
    def test_nested_static_tuple_preserves_relocations_and_zero_fill(self):
        self.assertEqual(defined_nested_relocation_read(), 16)

    def test_static_byte_arrays_preserve_truncation_encoding_and_zero_fill(self):
        self.assertEqual(defined_byte_fields_match(), 2)

    def test_python_static_access_takes_a_snapshot(self):
        initial = RuntimeCounter.value
        record = RuntimeCounter.record
        nested = RuntimeCounter.nested
        self.assertIsInstance(initial, pc_literal)
        self.assertEqual(write_runtime_counter(41), 41)
        current = RuntimeCounter.value
        self.assertEqual(argument_value(value=initial), 7)
        self.assertEqual(argument_value(current), 41)
        self.assertEqual(argument_record(record), 8)
        self.assertEqual(record.value, 7)
        self.assertEqual(nested.fields.value, 10)
        self.assertEqual(RuntimeCounter.nested.fields.value, 41)
        self.assertEqual(RuntimeCounter.record.value, return_record().value)
        self.assertEqual(argument_record((1, current)), 42)
        self.assertEqual(argument_record(ArgumentRecord(1, current)), 42)
        self.assertEqual(argument_union(NativeData.pc_union_seed), -8)
        self.assertEqual(hash(current), hash(argument_value(current)))
        write_runtime_counter(99)
        self.assertEqual(current, 41)
        self.assertEqual(RuntimeCounter.value, 99)

    def test_python_can_read_storage_before_any_native_user_is_defined(self):
        reference = PythonOnly.value
        self.assertEqual(argument_value(reference), 13)

        @compile(suffix='write_python_only')
        def write(value: i32) -> i32:
            PythonOnly.value = value
            return PythonOnly.value

        self.assertEqual(write(23), 23)
        self.assertEqual(argument_value(reference), 13)
        self.assertEqual(argument_value(PythonOnly.value), 23)

    def test_python_reads_a_thread_local_reference_in_the_calling_thread(self):
        initial = RuntimeCounter.per_thread
        self.assertEqual(write_thread_local_counter(17), 17)
        self.assertEqual(argument_value(initial), 91)
        self.assertEqual(argument_value(RuntimeCounter.per_thread), 17)
        with ThreadPoolExecutor(max_workers=1) as pool:
            self.assertEqual(pool.submit(lambda: int(RuntimeCounter.per_thread)).result(), 91)

    def test_union_alignment_does_not_widen_pointer_relocations(self):
        self.assertEqual(defined_aligned_relocation_read(), 37)

    def test_static_only_group_replays_ir_on_cache_hit(self):
        with tempfile.TemporaryDirectory(prefix='pc-static-replay-') as temporary:
            directory = Path(temporary)
            (directory / 'check.py').write_text('''\
from pathlib import Path
from pythoc import alias_global, compile, i32, static
from pythoc.build import flush_all_pending_outputs
from pythoc.build.output_manager import get_output_manager

@compile
class Globals:
    pc_replay_counter: static[i32] = 42
    untouched: static[i32] = 63

alias_global('pc_replay_counter', Globals.pc_replay_counter)

flush_all_pending_outputs()
manager = get_output_manager()
key = Globals._static_storage_groups['pc_replay_counter']
text = manager.get_ir_text(key)
assert 'Globals.pc_replay_counter' in text and 'global i32 42' in text, text
assert 'alias i32' in text, text
assert 'Globals.untouched' not in text, text
print(Path(manager.get_group(key)['obj_file']).stat().st_mtime_ns)
''')
            first = subprocess.check_output([sys.executable, 'check.py'], cwd=directory)
            second = subprocess.check_output([sys.executable, 'check.py'], cwd=directory)
            self.assertEqual(first, second)

    def test_duplicate_alias_points_to_second_declaration(self):
        output = StringIO()
        with (CompileSession(), patch.object(logger, 'raise_on_error', True),
              redirect_stderr(output), self.assertRaisesRegex(ValueError, 'Duplicate definition')):
            @compile
            class First:
                pc_duplicate_data: static[i32] = 1

            @compile
            class Second:
                pc_duplicate_data: static[i32] = 2

            alias_global('pc_duplicate_data', First.pc_duplicate_data)
            alias_global('pc_duplicate_data', Second.pc_duplicate_data)
            flush_all_pending_outputs()
        self.assertRegex(output.getvalue(), r'\[test_defined_global.py:\d+\] Duplicate definition')

    def test_indirect_function_conflicts_with_an_ordinary_alias(self):
        for indirect_first in (False, True):
            with (self.subTest(indirect_first=indirect_first), CompileSession(),
                  patch.object(logger, 'raise_on_error', True)):
                @compile
                def implementation() -> i32:
                    return 42

                @compile
                def resolver() -> func[i32]:
                    return implementation

                name = 'pc_indirect_alias_collision'
                if indirect_first:
                    indirect_function(name, resolver)
                    with self.assertRaisesRegex(ValueError, 'Duplicate definition'):
                        alias_global(name, implementation)
                else:
                    alias_global(name, implementation)
                    with self.assertRaisesRegex(ValueError, 'Duplicate definition'):
                        indirect_function(name, resolver)

    def test_packed_union_initializer_diagnoses_unaligned_relocation(self):
        @struct(alignment=8)
        class PackedField:
            tag: u8
            element: ptr[i32]

        @union
        class PackedRelocation:
            entry: PackedField

        output = StringIO()
        with (CompileSession(), patch.object(logger, 'raise_on_error', True),
              redirect_stderr(output), self.assertRaisesRegex(ValueError, 'relocation at offset 1')):
            @compile
            class PackedData:
                pc_packed_counter: static[i32] = 42
                pc_packed_relocation: static[PackedRelocation] = lambda: {
                    'entry': (1, ptr(PackedData.pc_packed_counter)),
                }

            alias_global('pc_packed_counter', PackedData.pc_packed_counter)
            alias_global('pc_packed_relocation', PackedData.pc_packed_relocation)
            flush_all_pending_outputs()
        self.assertRegex(output.getvalue(), r'\[test_defined_global.py:\d+:\d+\] Union initializer')

    def test_alias_conflicts_with_a_function_definition(self):
        with (CompileSession(), patch.object(logger, 'raise_on_error', True),
              self.assertRaisesRegex(ValueError, 'Conflicting declaration or definition')):
            @compile
            def pc_alias_function_collision() -> i32:
                return 0

            @compile
            class Globals:
                counter: static[i32] = 7

            alias_global('pc_alias_function_collision', Globals.counter)
            flush_all_pending_outputs()

    def test_conflicting_weak_declarations_are_rejected_in_both_orders(self):
        for weak in (True, False):
            with self.subTest(weak_first=weak), patch.object(logger, 'raise_on_error', True):
                module = ir.Module()
                first = extern_global(i32, 'pc_conflict', lib='', weak=weak)
                second = extern_global(i32, 'pc_conflict', lib='', weak=not weak)
                visitor = SimpleNamespace(module=module)
                first.lower_to_module(visitor)
                with self.assertRaisesRegex(TypeError, 'Conflicting linkage'):
                    second.lower_to_module(visitor)

    def test_named_runtime_union_initializer(self):
        self.assertEqual(runtime_union_initializer(39), 42)

    def test_deferred_initializer_must_name_its_actual_expression(self):
        def select(unused, *, initializer):
            return initializer

        with (CompileSession(), patch.object(logger, 'raise_on_error', True),
              self.assertRaisesRegex(TypeError, 'inline zero-argument lambda')):
            @compile
            class Ambiguous:
                pc_ambiguous_init: static[i32] = select(lambda: 11, initializer=lambda: 22)

            alias_global('pc_ambiguous_init', Ambiguous.pc_ambiguous_init)
            flush_all_pending_outputs()

    def test_deferred_initializer_rejects_discarded_runtime_work(self):
        with tempfile.TemporaryDirectory(prefix='pc-static-runtime-') as temporary:
            directory = Path(temporary)
            (directory / 'check.py').write_text('''\
from pythoc import alias_global, compile, i32, static
from pythoc.artifact import LinkPlan

@compile
def runtime() -> i32:
    return 1

@compile
class Globals:
    counter: static[i32] = lambda: (runtime(), 7)[1]

alias_global('pc_invalid_counter', Globals.counter)
LinkPlan.from_all_groups()
''')
            result = subprocess.run([sys.executable, 'check.py'], cwd=directory,
                                    text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('requires a compile-time constant initializer',
                          result.stdout + result.stderr)

    def test_cross_module_reference_links_the_storage_owner(self):
        with tempfile.TemporaryDirectory(prefix='pc-static-owner-') as temporary:
            directory = Path(temporary)
            (directory / 'provider.py').write_text('''\
from pythoc import alias_global, compile, i32, static

@compile
class Globals:
    pc_cross_module_counter: static[i32] = 19
    pc_cross_module_unused: static[i32] = 23

alias_global('pc_cross_module_counter', Globals.pc_cross_module_counter)
''')
            (directory / 'consumer.py').write_text('''\
from provider import Globals
from pythoc import alias_global, compile, i32

alias_global('pc_cross_module_unused', Globals.pc_cross_module_unused)

@compile
def read_counter() -> i32:
    return Globals.pc_cross_module_counter
''')
            (directory / 'check.py').write_text('''\
from pathlib import Path
import subprocess
from consumer import read_counter
from pythoc.artifact import LinkPlan

plan = LinkPlan.from_compiled_symbols([read_counter])
assert len(plan.obj_files) == 2
client = Path('client')
subprocess.run(['cc', 'client.c', *plan.obj_files, '-o', client], check=True)
subprocess.run([client.resolve()], check=True)
assert read_counter() == 19
''')
            (directory / 'client.c').write_text('''\
extern int pc_cross_module_counter, pc_cross_module_unused;
extern int read_counter(void);
int main(void) {
    if (pc_cross_module_unused != 23 || read_counter() != 19)
        return 1;
    pc_cross_module_counter = 37;
    return read_counter() != 37;
}
''')
            subprocess.run([sys.executable, 'check.py'], cwd=directory, check=True)

    def test_internal_alias_bindings_keep_separate_storage_across_modules(self):
        with tempfile.TemporaryDirectory(prefix='pc-static-aliases-') as temporary:
            directory = Path(temporary)
            for name, initial in (('left', 12), ('right', 34)):
                (directory / f'{name}.py').write_text(f'''\
from pythoc import alias_global, compile, i32, static, thread_local

@compile(linkage='internal')
class Storage:
    value: static[i32] = {initial}
    local: thread_local[i32] = {initial}

counter = alias_global('counter', Storage.value, linkage='internal')
tls = alias_global('tls', Storage.local, linkage='internal')
alias_global('{name}_counter', Storage.value, linkage='internal')
''')
            (directory / 'check.py').write_text('''\
from left import counter as first, tls as first_tls
from right import counter as second, tls as second_tls
from pythoc import compile, extern_global, i32, ptr, static

first_declared = extern_global(i32, 'left_counter', linkage='internal')

@compile(linkage='internal')
class Addresses:
    first: static[ptr[i32]] = lambda: ptr(first)

@compile
def update() -> i32:
    if (ptr(first) == ptr(second) or ptr(first) != ptr(first_declared)
            or first_tls != 12 or second_tls != 34):
        return -1
    first += 3
    first_tls += 1
    return Addresses.first[0] + second + first_tls + second_tls

assert update() == 96
assert first.value == first_declared.value == 15 and second.value == 34
''')
            subprocess.run([sys.executable, 'check.py'], cwd=directory, check=True)

    def test_external_data_visibility_does_not_create_an_initializer(self):
        module = ir.Module()
        for visibility, weak in [('hidden', False), ('protected', True)]:
            symbol_name = 'pc_' + visibility
            global_binding = extern_global(array[i32, 0], symbol_name, lib='',
                                           visibility=visibility, weak=weak)
            global_binding.lower_to_module(SimpleNamespace(module=module))
            linkage = 'extern_weak' if weak else 'external'
            self.assertIn(f'@"{symbol_name}" = {linkage} {visibility} global [0 x i32]',
                          str(module).splitlines())
        binding.parse_assembly(str(module)).verify()

    @unittest.skipUnless(sys.platform.startswith('linux'), 'requires ELF start and stop symbols')
    def test_linker_discovers_retained_internal_entries(self):
        objects = LinkPlan.from_compiled_symbols([defined_global_read]).obj_files
        with tempfile.TemporaryDirectory(prefix='pc-defined-section-') as temporary:
            directory = Path(temporary)
            source = directory / 'consumer.c'
            source.write_text('''\
extern int __start_pc_test_entries[], __stop_pc_test_entries[];
int main(void) {
    int *begin = __start_pc_test_entries;
    return __stop_pc_test_entries - begin != 2 || begin[0] + begin[1] != 40;
}
''')
            output = directory / 'consumer'
            subprocess.run(['cc', source, *objects, '-o', output], check=True)
            subprocess.run([output], check=True)

    def test_native_client_reads_and_writes_defined_storage(self):
        roots = [defined_global_read, defined_array_read, defined_union_read,
                 defined_relocated_union_read, defined_aligned_relocation_read,
                 read_shared_counter, increment_shared_counter, captured_counter,
                 read_local_relocation]
        objects = LinkPlan.from_compiled_symbols(roots).obj_files
        with tempfile.TemporaryDirectory(prefix='pc-defined-global-') as tmp:
            directory = Path(tmp)
            source = directory / 'consumer.c'
            source.write_text('''\
#include <stdint.h>
extern int pc_defined_counter, pc_defined_array[3], pc_defined_zero, *pc_counter_address;
extern int *pc_array_element, pc_legacy_counter;
extern uintptr_t pc_address_as_word;
#ifdef __APPLE__
extern int prefixed_marker __asm__("_abi_v2.marker");
#else
extern int prefixed_marker __asm__("abi_v2.marker");
#endif
extern union { struct { uint8_t tag; int count; } small; uint8_t bytes[16]; } pc_union_seed;
extern union {
    struct { uint8_t tag; int *element; int count; } entry;
    uint8_t bytes[32];
} pc_relocated_union;
extern union __attribute__((aligned(16))) { int *address; } pc_aligned_relocation;
extern int defined_global_read(void), defined_array_read(void);
extern int defined_union_read(void), defined_relocated_union_read(void);
extern int read_shared_counter(void), pc_increment_shared(void);
extern int captured_counter(void);
extern int read_local_relocation(void);
int main(void) {
    if (pc_defined_counter != 37 || pc_defined_array[2] != 9 || pc_defined_zero ||
        prefixed_marker != 28 ||
        pc_counter_address != &pc_defined_counter || (uintptr_t)pc_counter_address % 32 ||
        pc_array_element != &pc_defined_array[2] || *pc_array_element != 9 ||
        pc_address_as_word != (uintptr_t)&pc_defined_array[1] ||
        pc_union_seed.small.tag != 9 || pc_union_seed.small.count != -17 ||
        pc_union_seed.bytes[1] || pc_union_seed.bytes[12] || defined_union_read() != -17 ||
        pc_relocated_union.entry.tag != 13 || pc_relocated_union.entry.element != &pc_defined_array[2] ||
        pc_relocated_union.entry.count != -21 || pc_relocated_union.bytes[31] ||
        pc_aligned_relocation.address != &pc_defined_counter || (uintptr_t)&pc_aligned_relocation % 16 ||
        defined_relocated_union_read() != 9 || read_local_relocation() != 42)
        return 1;
    pc_legacy_counter = 12;
    pc_defined_array[1] = 13;
    if (read_shared_counter() != 5 || pc_increment_shared() != 6 || read_shared_counter() != 6)
        return 1;
    return defined_global_read() != 12 || defined_array_read() != 13 ||
           captured_counter() != 37;
}
''')
            consumer = compile_c_to_object(str(source), str(directory / 'consumer.o'))
            output = directory / ('consumer.exe' if sys.platform == 'win32' else 'consumer')
            link_files([consumer, *objects], str(output), link_objects=[], link_libraries=[])
            subprocess.run([output], check=True)


if __name__ == '__main__':
    unittest.main()
