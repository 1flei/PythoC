"""Optimized native loops preserve pointer aliases and observable effects."""

import os
import tempfile
import unittest
from pathlib import Path

from pythoc import array, compile, i32, i64, ptr, static, u64
from pythoc.session import CompileSession
from pythoc.build import flush_all_pending_outputs
from pythoc.build.output_manager import get_output_manager
from pythoc.config import config


@compile
def dispatch(first: ptr[u64], second: ptr[u64], count: i64) -> u64:
    current: ptr[u64] = first
    other: ptr[u64] = second
    i: i64 = 0
    while i < count:
        mode: i64 = i % i64(3)
        if mode == i64(0):
            current = first
            other = second
        elif mode == i64(1):
            current = second
            other = first
        else:
            saved: ptr[u64] = current
            current = other
            other = saved
        index: i64 = i % i64(8)
        source: i64 = (i + i64(3)) % i64(8)
        current[index] = (other[source] + u64(i) * u64(17)) & u64(65535)
        other[index] = (current[index] + other[index]) & u64(65535)
        i = i + i64(1)
    result: u64 = 0
    i = i64(0)
    while i < i64(8):
        result = result + first[i] * u64(i + i64(1))
        result = result + second[i] * u64(i + i64(9))
        i = i + i64(1)
    return result


@compile
def run_dispatch(count: i64, alias: i32) -> u64:
    first: array[u64, 8]
    second: array[u64, 8]
    i: i64 = 0
    while i < i64(8):
        first[i] = u64(i) * u64(7) + u64(1)
        second[i] = u64(i) * u64(13) + u64(3)
        i = i + i64(1)
    p: ptr[u64] = ptr(first[0])
    q: ptr[u64] = ptr(second[0])
    if alias != i32(0):
        q = p
    return dispatch(p, q, count)


@compile
class Effects:
    calls: static[i64] = 0


@compile(attrs={'noinline'})
def record_effect() -> i64:
    Effects.calls = Effects.calls + i64(1)
    return i64(123)


@compile
def run_effects(count: i64) -> i64:
    Effects.calls = i64(0)
    i: i64 = 0
    while i < count:
        unused: i64 = record_effect() * i64(0)
        i = i + i64(1)
    return Effects.calls


def reference(count, alias):
    first = [i * 7 + 1 for i in range(8)]
    second = first if alias else [i * 13 + 3 for i in range(8)]
    current, other = first, second
    for i in range(count):
        if i % 3 == 0:
            current, other = first, second
        elif i % 3 == 1:
            current, other = second, first
        else:
            current, other = other, current
        index, source = i % 8, (i + 3) % 8
        current[index] = (other[source] + i * 17) & 65535
        other[index] = (current[index] + other[index]) & 65535
    return sum(first[i] * (i + 1) + second[i] * (i + 9) for i in range(8))


class OptimizationPipelineTest(unittest.TestCase):
    def test_inspect_published_ir_after_cold_and_cached_builds(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(directory.name)
        results = []
        for _ in range(2):
            with CompileSession(), config.override(opt_level=2, save_ir=False, save_unopt_ir=False):
                @compile
                def increment(value: i64) -> i64:
                    slot: i64 = value
                    return slot + 1

                flush_all_pending_outputs()
                manager = get_output_manager()
                key = increment._group_key
                obj = Path(manager.get_group(key)['obj_file'])
                mtime = obj.stat().st_mtime_ns
                with config.override(opt_level=0):
                    text = manager.get_ir_text(key)
                self.assertIn('add ', text)
                self.assertNotIn('alloca ', text)
                self.assertEqual(obj.stat().st_mtime_ns, mtime)
                self.assertFalse(obj.with_suffix('.ll').exists())
                results.append((mtime, text))
        self.assertEqual(results[0], results[1])

    def test_loop_dispatch_and_aliasing(self):
        for count in [0, 1, 2, 3, 15, 127, 1007]:
            for alias in [0, 1]:
                with self.subTest(count=count, alias=alias):
                    self.assertEqual(run_dispatch(count, alias), reference(count, alias))

    def test_unused_results_do_not_remove_effects(self):
        for count in [0, 1, 17, 1007]:
            self.assertEqual(run_effects(count), count)


if __name__ == '__main__':
    unittest.main()
