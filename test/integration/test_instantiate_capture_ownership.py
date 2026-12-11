"""Instantiated captures preserve Python constants and move linear state."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from pythoc import compile, consume, i32, linear, ptr, struct, void
from pythoc import instantiate
from test.utils.test_utils import DeferredTestCase, expect_error


@compile
def type_capture() -> i32:
    Record = struct[value: i32]

    def work(x: i32) -> i32:
        value: Record
        value.value = x
        return value.value + 1

    closure = instantiate(work)
    state = closure.init()
    return closure.call(ptr(state), 41)


@compile
def none_capture() -> i32:
    captured = None

    def work() -> i32:
        if captured is None:
            return 42
        return 0

    closure = instantiate(work)
    state = closure.init()
    return closure.call(ptr(state))


@compile
def unused_parameter_capture() -> i32:
    captured = 10

    def work(__pc_capture_captured: i32) -> i32:
        return captured

    closure = instantiate(work)
    state = closure.init()
    return closure.call(ptr(state), 99)


@compile
def transfer_capture() -> i32:
    token = linear()

    def work() -> i32:
        consume(token)
        return 42

    closure = instantiate(work)
    state = closure.init()
    consume(state.token)
    return 42


@compile
def instantiate_twice() -> i32:
    captured: i32 = 40

    def work(value: i32) -> i32:
        return captured + value

    first = instantiate(work)
    second = instantiate(work)
    state = first.init()
    return second.call(ptr(state), 2)


@expect_error(['consumed'], suffix='capture_source_reuse')
def error_source_reuse():
    @compile(suffix='capture_source_reuse')
    def invalid() -> void:
        token = linear()

        def work() -> void:
            consume(token)

        closure = instantiate(work)
        state = closure.init()
        consume(state.token)
        consume(token)


@expect_error(['consumed'], suffix='capture_init_twice')
def error_init_twice():
    @compile(suffix='capture_init_twice')
    def invalid() -> void:
        token = linear()

        def work() -> void:
            consume(token)

        closure = instantiate(work)
        first = closure.init()
        second = closure.init()
        consume(first.token)
        consume(second.token)


class InstantiateCaptureTest(DeferredTestCase):
    def test_generated_artifact_identity_survives_a_new_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / 'probe.py'
            source.write_text('''\
import json
from pythoc.artifact import LinkPlan
from test.integration.test_instantiate_capture_ownership import type_capture

print(json.dumps(sorted(LinkPlan.from_compiled_symbols([type_capture]).obj_files)))
''')
            repository = Path(__file__).resolve().parents[2]
            plans = []
            for seed in ('19', '23'):
                workdir = directory / seed
                workdir.mkdir()
                environment = dict(os.environ, PYTHONPATH=str(repository), PYTHONHASHSEED=seed)
                result = subprocess.check_output(
                    [sys.executable, str(source)], cwd=workdir, env=environment, text=True,
                )
                plans.append(json.loads(result))
            self.assertGreater(len(plans[0]), 1)
            self.assertEqual(plans[0], plans[1])

    def test_none_capture(self):
        self.assertEqual(none_capture(), 42)

    def test_unused_parameter_cannot_shadow_capture(self):
        self.assertEqual(unused_parameter_capture(), 10)

    def test_local_type_capture(self):
        self.assertEqual(type_capture(), 42)

    def test_init_moves_linear_capture_into_state(self):
        self.assertEqual(transfer_capture(), 42)

    def test_repeated_instantiation_shares_the_state_type(self):
        self.assertEqual(instantiate_twice(), 42)

    def test_source_cannot_be_reused_after_init(self):
        passed, message = error_source_reuse()
        self.assertTrue(passed, message)

    def test_linear_capture_cannot_be_initialized_twice(self):
        passed, message = error_init_twice()
        self.assertTrue(passed, message)


if __name__ == '__main__':
    unittest.main()
