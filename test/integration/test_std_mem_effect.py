"""Execute std containers with a non-libc pointer and a tracked allocator."""

import os
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from pythoc import compile, effect, i32, i64, u8, u64, ptr, void, static, nullptr
from pythoc.build.output_manager import clear_failed_group
from pythoc.build import flush_all_pending_outputs
from pythoc.libc.string import memcpy
from pythoc.std.map import FlatHashMap
from pythoc.std.mem import DefaultMem
from pythoc.std.mem_pool import PoolMem
from pythoc.std.set import FlatHashSet
from pythoc.std.vector import Vector
from pythoc.type_descriptor import same_type
from effect_lib.std_mem_clients import make_clients
from test.utils.test_utils import DeferredTestCase


@compile
class AllocationCounts:
    mallocs: static[i64] = 0
    reallocs: static[i64] = 0
    frees: static[i64] = 0
    live: static[i64] = 0
    errors: static[i64] = 0


@compile
def tracked_malloc(size: u64) -> ptr[void]:
    raw = ptr[u64](DefaultMem.malloc(size + u64(16)))
    raw[0] = u64(0x5043545241434B)
    raw[1] = size
    AllocationCounts.mallocs += 1
    AllocationCounts.live += 1
    return ptr[void](ptr[u8](raw) + 16)


@compile
def tracked_free(p: ptr[void]) -> void:
    if p == nullptr:
        return
    raw = ptr[u64](ptr[u8](p) - 16)
    if raw[0] != u64(0x5043545241434B):
        AllocationCounts.errors += 1
        return
    raw[0] = u64(0)
    AllocationCounts.frees += 1
    AllocationCounts.live -= 1
    DefaultMem.free(ptr[void](raw))


@compile
def tracked_realloc(p: ptr[void], size: u64) -> ptr[void]:
    AllocationCounts.reallocs += 1
    if p == nullptr:
        return tracked_malloc(size)
    if size == u64(0):
        tracked_free(p)
        return nullptr
    raw = ptr[u64](ptr[u8](p) - 16)
    old_size: u64 = raw[1]
    copied: u64 = size
    if old_size < copied:
        copied = old_size
    new_p = tracked_malloc(size)
    memcpy(new_p, p, copied)
    tracked_free(p)
    return new_p


@compile
def reset_counts() -> void:
    AllocationCounts.mallocs = 0
    AllocationCounts.reallocs = 0
    AllocationCounts.frees = 0
    AllocationCounts.live = 0
    AllocationCounts.errors = 0


@compile
def malloc_count() -> i64:
    return AllocationCounts.mallocs


@compile
def realloc_count() -> i64:
    return AllocationCounts.reallocs


@compile
def free_count() -> i64:
    return AllocationCounts.frees


@compile
def live_count() -> i64:
    return AllocationCounts.live


@compile
def error_count() -> i64:
    return AllocationCounts.errors


TrackedMem = SimpleNamespace(
    malloc=tracked_malloc, realloc=tracked_realloc, free=tracked_free,
)
default_clients = make_clients()
with effect(mem=TrackedMem, suffix='std_tracked_mem'):
    tracked_clients = make_clients()
    with effect(unrelated=13, suffix='std_tracked_trace'):
        AliasVector = Vector(i32, 0)
        AliasMap = FlatHashMap(i32, i64)
        AliasSet = FlatHashSet(i32)
        from effect_lib.std_mem_clients import vector_from_import as tracked_import
with effect(mem=PoolMem, suffix='std_pooled_mem'):
    pooled_clients = make_clients()

TrackedVector, TrackedMap, TrackedSet = tracked_clients.types


@compile
def shared_heap_owners() -> i32:
    v: TrackedVector
    m: TrackedMap
    s: TrackedSet
    TrackedVector.init(ptr(v))
    TrackedMap.init(ptr(m))
    TrackedSet.init(ptr(s))
    for i in range(9):
        TrackedVector.push_back(ptr(v), i)
    TrackedMap.insert(ptr(m), 1, 42)
    TrackedSet.insert(ptr(s), 2)
    copied: AliasVector = v
    result = AliasVector.get(ptr(copied), 8) + i32(AliasMap.find(ptr(m), 1)[0])
    result += i32(AliasSet.contains(ptr(s), 2))
    AliasVector.destroy(ptr(copied))
    AliasMap.destroy(ptr(m))
    AliasSet.destroy(ptr(s))
    return result


def make_deferred_vector_client(expected):
    @compile(suffix=expected)
    def run() -> i32:
        V = Vector(i32, 0)
        value: expected
        expected.init(ptr(value))
        V.push_back(ptr(value), 42)
        result = expected.get(ptr(value), 0)
        V.destroy(ptr(value))
        return result
    return run


class TestStdMemEffect(DeferredTestCase):
    def setUp(self):
        reset_counts()

    def assert_balanced(self, mallocs, reallocs=0):
        self.assertEqual(malloc_count(), mallocs)
        self.assertEqual(realloc_count(), reallocs)
        self.assertEqual(free_count(), mallocs)
        self.assertEqual(live_count(), 0)
        self.assertEqual(error_count(), 0)

    def test_inline_vector_needs_no_allocation(self):
        self.assertEqual(tracked_clients.small_vector(4), sum(3 * i + 1 for i in range(4)))
        self.assert_balanced(0)

    def test_vector_spill_and_repeated_realloc(self):
        self.assertEqual(tracked_clients.small_vector(65), sum(3 * i + 1 for i in range(65)))
        self.assert_balanced(5, 4)

    def test_heap_vector_uses_matching_provider(self):
        self.assertEqual(tracked_clients.heap_vector(65), sum(3 * i + 1 for i in range(65)))
        self.assert_balanced(6, 5)

    def test_set_rehash_and_destroy_use_matching_provider(self):
        self.assertEqual(tracked_clients.hash_set(128), sum(range(128)))
        self.assert_balanced(10)

    def test_map_rehash_and_destroy_use_matching_provider(self):
        self.assertEqual(tracked_clients.hash_map(128), sum(3 * i + 1 for i in range(128)))
        self.assert_balanced(15)

    def test_default_and_pool_bindings_coexist_with_tracked_binding(self):
        for clients in (default_clients, pooled_clients):
            self.assertEqual(clients.small_vector(65), sum(3 * i + 1 for i in range(65)))
            self.assertEqual(clients.heap_vector(65), sum(3 * i + 1 for i in range(65)))
            self.assertEqual(clients.hash_set(128), sum(range(128)))
            self.assertEqual(clients.hash_map(128), sum(3 * i + 1 for i in range(128)))
        self.assert_balanced(0)

    def test_inherited_mem_suffix_shares_live_storage(self):
        self.assertEqual(shared_heap_owners(), 51)
        self.assert_balanced(8, 2)
        for tracked, alias in zip(tracked_clients.types, (AliasVector, AliasMap, AliasSet)):
            self.assertTrue(same_type(tracked, alias))

    def test_explicit_suffix_distinguishes_even_the_default_allocator(self):
        with effect(mem=DefaultMem, suffix='explicit_std_mem'):
            explicit = Vector(i32)
        with effect(unrelated=17, suffix='unrelated_to_std_mem'):
            default = Vector(i32)
        with effect(mem=DefaultMem, suffix='explicit_std_mem'):
            repeated = Vector(i32)
        self.assertTrue(same_type(default_clients.types[0], default))
        self.assertFalse(same_type(default, explicit))
        self.assertTrue(same_type(explicit, repeated))

    def test_deferred_factory_inherits_the_mem_binding_suffix(self):
        with effect(mem=TrackedMem, suffix='std_tracked_mem'):
            with effect(unrelated=7, suffix='deferred_vector_trace'):
                run = make_deferred_vector_client(TrackedVector)
        self.assertEqual(run(), 42)
        self.assert_balanced(1)

    def test_imported_function_builds_vector_with_its_captured_allocator(self):
        with effect(mem=PoolMem, suffix='std_pooled_mem'):
            self.assertEqual(tracked_import(), 37)
        self.assert_balanced(1)

    def test_factory_keeps_its_lexical_default_during_deferred_compilation(self):
        previous = effect.get_effect_impl('mem')
        effect.default(mem=TrackedMem)
        try:
            with effect(unrelated=7, suffix='deferred_vector_unrelated'):
                run = make_deferred_vector_client(default_clients.types[0])
            self.assertEqual(run(), 42)
            self.assert_balanced(0)
        finally:
            effect.default(mem=previous)

    def test_distinct_allocator_suffixes_reject_cross_heap_destroy(self):
        other = SimpleNamespace(**vars(TrackedMem))
        with effect(mem=other, suffix='std_separate_heap'):
            other_types = Vector(i32, 0), FlatHashMap(i32, i64), FlatHashSet(i32)
        for source, target in zip(tracked_clients.types, other_types):
            with self.subTest(container=source.__name__):
                self.assertFalse(same_type(source, target))

                @compile(suffix=('distinct_provider', source.__name__))
                def bad_destroy(value: ptr[source]) -> void:
                    target.destroy(value)

                self.assert_wrong_heap(bad_destroy)

    def test_reusing_an_import_suffix_checks_its_allocator_binding(self):
        other = SimpleNamespace(**vars(TrackedMem))
        with self.assertRaisesRegex(ValueError, 'different import bindings'):
            with effect(mem=other, suffix='std_tracked_mem'):
                Vector(i32)

    def test_different_heaps_reject_typed_calls_and_value_copies(self):
        for source, target in zip(tracked_clients.types, default_clients.types):
            with self.subTest(container=source.__name__):
                self.assertFalse(same_type(source, target))
                self.assertEqual(source.get_layout(), target.get_layout())

                @compile(suffix=('wrong_heap_pointer', source.__name__))
                def bad_destroy(value: ptr[source]) -> void:
                    target.destroy(value)

                self.assert_wrong_heap(bad_destroy)

                @compile(suffix=('wrong_heap_copy', source.__name__))
                def bad_copy(value: source) -> target:
                    copied: target = value
                    return copied

                self.assert_wrong_heap(bad_copy)

    def assert_wrong_heap(self, wrapper):
        try:
            with self.assertRaisesRegex(TypeError, 'specializations of .* differ in mem'):
                flush_all_pending_outputs()
        finally:
            clear_failed_group(wrapper._binding.group_key)


if __name__ == '__main__':
    unittest.main()
