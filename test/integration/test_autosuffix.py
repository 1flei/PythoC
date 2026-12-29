"""Execute automatic specializations and verify object reuse across processes."""

import ast
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

from pythoc import (
    compile, config, effect, enum, extern, i32, inline, instantiate, meta,
    nullptr, poly, ptr, refined, sizeof, union,
)
from pythoc.autosuffix import can_specialize, register
from pythoc.build import flush_all_pending_outputs
from pythoc.session import CompileSession


class Settings:
    def __init__(self, offset):
        self.offset = offset
        self.session = object()

    def __pc_identity__(self):
        return self.offset


class ExternalProvider:
    def __init__(self, apply):
        self.apply = apply


@register(ExternalProvider)
def provider_key(provider):
    return provider.apply


@compile
def inc(x: i32) -> i32:
    return x + 1


@compile
def double(x: i32) -> i32:
    return x * 2


def apply_to(kernel):
    @compile(autosuffix=True)
    def apply(x: i32) -> i32:
        return kernel(x)

    return apply


def make_adder(offset):
    @compile(autosuffix=True)
    def add(x: i32, y: i32 = offset) -> i32:
        return x + y

    return add


def make_reader(op):
    @compile
    def items() -> i32:
        yield op(i32(3))

    @compile(autosuffix=True)
    def read_item() -> i32:
        api = instantiate(items)
        state = api.init()
        api.next(ptr(state))
        return api.value(ptr(state))

    return read_item


def bind_closure(State, call):
    @compile(autosuffix=True)
    def invoke(state: State, i: i32) -> i32:
        return call(ptr(state), i)

    return invoke


def generate(offset):
    helper = meta.func('helper', [], i32, ast.parse('return offset').body,
                       required_globals={'offset': offset})
    primary = meta.func('primary', [], i32, ast.parse('return helper() * 2').body)
    return meta.compile_artifact(meta.artifact(primary, helpers=(helper,)), autosuffix=True)


def load(kernel, offset, provider=SimpleNamespace):
    with effect(auto_transform=provider(apply=kernel), autosuffix=True):
        with effect(auto_offset=offset, autosuffix=True):
            from test.integration.fixtures.autosuffix_effect import read
    return read


def select_kernel():
    return KERNEL


@inline
def evaluate(x: i32) -> i32:
    op = select_kernel()
    return op(x)


def worker():
    @compile(autosuffix=True)
    def selected(x: i32) -> i32:
        return KERNEL(x) + OFFSET

    settings = Settings(OFFSET)

    @compile(autosuffix=True)
    def configured(x: i32) -> i32:
        return x + settings.offset

    proof = refined[i32, 'large-tag-' * 1000 + str(OFFSET)]

    @compile(autosuffix=True)
    def type_size() -> i32:
        return i32(sizeof(proof))

    class Word(i32):
        @classmethod
        def __pc_identity__(cls):
            return ('vendor', 'word', OFFSET)

    @compile(autosuffix=True)
    def word_size() -> i32:
        return i32(sizeof(Word))

    indirect = apply_to(evaluate)
    adder = make_adder(OFFSET)

    @compile(suffix=configured)
    def explicit(x: i32) -> i32:
        return configured(x)

    reader = make_reader(KERNEL)
    imported = load(KERNEL, OFFSET, ExternalProvider)

    def run(fn, *args):
        result = int(fn(*args))
        obj = Path(fn._binding.so_file).with_suffix('.o')
        return fn._actual_func_name, result, obj.stat().st_mtime_ns

    print(json.dumps({
        'selected': run(selected, 5),
        'imported': run(imported),
        'indirect': run(indirect, 5),
        'configured': run(configured, 5),
        'type_size': run(type_size),
        'word_size': run(word_size),
        'adder': run(adder, 5),
        'explicit': run(explicit, 5),
        'reader': run(reader),
    }))


class AutoSuffixIntegrationTest(unittest.TestCase):
    def test_decorated_class_as_provider_and_direct_capture(self):
        def left(decorate):
            @decorate
            class Provider:
                word: i32

            Provider.apply = inc
            return Provider

        def right(decorate):
            @decorate
            class Provider:
                word: i32

            Provider.apply = double
            return Provider

        def dynamic(decorate, kernel):
            @decorate
            class Provider:
                word: i32

                @classmethod
                def __pc_identity__(cls):
                    return cls.apply

            Provider.apply = kernel
            return Provider

        def direct(provider):
            @compile(autosuffix=True)
            def call_direct(x: i32) -> i32:
                return provider.apply(x)

            return call_direct

        def scoped(provider):
            with effect(auto_op=provider, autosuffix=True):
                @compile(autosuffix=True)
                def call_scoped(x: i32) -> i32:
                    return effect.auto_op.apply(x)

            return call_scoped

        for decorate in (compile, union, enum):
            pairs = ((left(decorate), right(decorate)),
                     (dynamic(decorate, inc), dynamic(decorate, double)))
            for first, second in pairs:
                for select in (direct, scoped):
                    with self.subTest(decorate=decorate, provider=first.__qualname__,
                                      select=select.__name__):
                        a, b = select(first), select(second)
                        self.assertEqual([a(5), b(5), select(first)(5)], [6, 10, 6])

    def test_query_selects_automatic_or_explicit_callee(self):
        @compile(suffix=object())
        def local(x: i32) -> i32:
            return x - 1

        def make(kernel):
            options = ({'autosuffix': True} if can_specialize(kernel)
                       else {'suffix': (kernel,)})

            @compile(**options)
            def invoke(x: i32) -> i32:
                return kernel(x)

            return invoke

        @inline
        def wrapped(x: i32) -> i32:
            return inc(x)

        self.assertTrue(can_specialize((inc, wrapped, poly(inc, double))))
        self.assertFalse(can_specialize((inc, poly(double, local))))
        self.assertFalse(can_specialize(local))
        self.assertEqual([make(inc)(5), make(local)(5), make(inc)(5)], [6, 4, 6])
        self.assertFalse(can_specialize(local))

    def test_null_pointer_is_a_constant(self):
        @compile(autosuffix=True)
        def is_null(p: ptr[i32]) -> i32:
            return i32(p == nullptr)

        self.assertEqual(is_null(None), 1)
        self.assertEqual(is_null(ctypes.pointer(ctypes.c_int32(0))), 0)

    def test_poly_dispatch_and_template_cache(self):
        def template(op):
            def select(T):
                if T is i32:
                    return op
                return NotImplemented

            return select

        def decline(T):
            return NotImplemented

        for a, b in ((poly(inc), poly(double)),
                     (poly(double, inc), poly(inc, double)),
                     (poly().append_template(template(inc)).append_template(decline),
                      poly().append_template(template(double)))):
            first, other = apply_to(a), apply_to(b)
            self.assertEqual([first(5), other(5)], [6, 10])
            self.assertEqual(first._compile_suffix, apply_to(a)._compile_suffix)

    def test_extern_attrs(self):
        @extern(name='abs', attrs={'nounwind'})
        def magnitude(x: i32) -> i32:
            pass

        self.assertEqual(apply_to(magnitude)(-7), 7)

    def test_native_defaults_select_the_correct_python_adapter(self):
        a, b, again = map(make_adder, (1, 2, 1))
        self.assertNotEqual(a._compile_suffix, b._compile_suffix)
        self.assertEqual(a._compile_suffix, again._compile_suffix)
        self.assertEqual([a(3), b(3), b(x=3), b(3, 8), again(3)], [4, 5, 5, 11, 4])

    def test_yield_state_machine_uses_lexical_target(self):
        a, b, again = map(make_reader, (double, inc, double))
        self.assertNotEqual(a._compile_suffix, b._compile_suffix)
        self.assertEqual(a._compile_suffix, again._compile_suffix)
        self.assertEqual([a(), b(), again()], [6, 4, 6])

    def test_yield_producer_suffix_survives_instantiation(self):
        def make(op):
            @compile(suffix=op.__name__)
            def items() -> i32:
                yield op(i32(3))

            return instantiate(items)

        left, right = make(inc), make(double)
        self.assertNotEqual(left.next._compile_suffix, right.next._compile_suffix)
        self.assertEqual(left.next._compile_suffix, make(inc).next._compile_suffix)

        @compile(suffix='two_producers')
        def read_both() -> i32:
            a = left.init()
            b = right.init()
            left.next(ptr(a))
            right.next(ptr(b))
            return left.value(ptr(a)) * 10 + right.value(ptr(b))

        self.assertEqual(read_both(), 46)

    def test_instantiated_yield_call_with_constant_arguments(self):
        def make(op, automatic):
            @compile
            def items(value: i32) -> i32:
                yield op(value)

            @compile(autosuffix=automatic, suffix=None if automatic else op.__name__)
            def read_arg() -> i32:
                api = instantiate(items(i32(3)))
                state = api.init()
                api.next(ptr(state))
                return api.value(ptr(state))

            return read_arg

        for automatic in (True, False):
            with self.subTest(automatic=automatic):
                a, b = make(inc, automatic), make(double, automatic)
                self.assertEqual([a(), b(), a()], [4, 6, 4])

    def test_instantiated_generator_expression_in_auto_caller(self):
        @compile(autosuffix=True)
        def read_literal() -> i32:
            api = instantiate(7 for index in range(2))
            state = api.init()
            api.next(ptr(state))
            return api.value(ptr(state))

        self.assertEqual(read_literal(), 7)

    def test_instantiated_inline_call(self):
        @compile(autosuffix=True)
        def run_instantiated(x: i32) -> i32:
            def add(i):
                return x + i

            def mul(i):
                return x * i

            a = instantiate(add)
            b = instantiate(mul)
            first = bind_closure(a.State, a.call)
            second = bind_closure(b.State, b.call)
            return first(a.init(), i32(3)) - second(b.init(), i32(3))

        self.assertEqual(run_instantiated(5), -7)
        self.assertEqual(run_instantiated(7), -11)

    def test_inline_closure_identity_is_local_to_the_caller(self):
        states = []

        def bind(state, call):
            states.append(state)
            return bind_closure(state, call)

        @inline
        def visit_at(x: i32) -> i32:
            def visit(i):
                return x + i

            api = instantiate(visit)
            invoke = bind(api.State, api.call)
            return invoke(api.init(), i32(3))

        def make(offset):
            @compile(autosuffix=True)
            def caller(x: i32) -> i32:
                return visit_at(x) + offset

            return caller

        with tempfile.TemporaryDirectory() as directory:
            with config.override(build_dir=directory), CompileSession():
                make(1)
                make(2)
                flush_all_pending_outputs()
                self.assertEqual(len(states), 2)
                self.assertEqual(states[0]._compile_suffix.identity,
                                 states[1]._compile_suffix.identity)

    def test_instantiated_inline_call_uses_lexical_target(self):
        def make(op, automatic):
            @compile(autosuffix=automatic, suffix=None if automatic else op.__name__)
            def outer(x: i32) -> i32:
                def visit(i):
                    return x + op(i)

                api = instantiate(visit)
                run = bind_closure(api.State, api.call)
                return run(api.init(), i32(3))

            return outer

        for automatic, first, second, expected in (
            (True, inc, double, [9, 11, 11]),
            (False, double, inc, [11, 9, 13]),
        ):
            with self.subTest(automatic=automatic):
                a, b = make(first, automatic), make(second, automatic)
                self.assertEqual([a(5), b(5), a(7)], expected)

    def test_instantiated_typed_call_respects_explicit_specialization(self):
        def make(op):
            @compile(suffix=op.__name__)
            def typed_outer(x: i32) -> i32:
                def visit(i: i32) -> i32:
                    return x + op(i)

                api = instantiate(visit)
                run = bind_closure(api.State, api.call)
                return run(api.init(), i32(3))

            return typed_outer

        a, b = make(inc), make(double)
        self.assertEqual([a(5), b(5), a(7)], [9, 11, 11])

    def test_registered_provider_in_effect_import(self):
        def read_with(fn):
            with effect(autosuffix=True, auto_transform=ExternalProvider(fn), auto_offset=4):
                from test.integration.fixtures.autosuffix_effect import read
            return read

        a, b, c = map(read_with, (inc, double, inc))
        self.assertIs(a, c)
        self.assertNotEqual(a._effect_suffix, b._effect_suffix)
        self.assertEqual([a(), b(), c()], [5, 8, 5])

    def test_custom_factory_input_and_generated_binding(self):
        calls = []

        @meta.compile_factory(autosuffix=True)
        def make(settings):
            calls.append(settings.offset)
            return meta.func('produce', [], i32, ast.parse('return settings.offset').body,
                             required_globals={'settings': settings})

        a, b, c = (make(Settings(offset)) for offset in (3, 5, 3))
        self.assertIs(a, c)
        self.assertNotEqual(a._compile_suffix, b._compile_suffix)
        self.assertEqual(calls, [3, 5])
        self.assertEqual([a(), b()], [3, 5])

    def test_generated_caller_through_inline_and_python_factory(self):
        def indexed(closure):
            State = closure.State

            @inline
            def run(state: State, index: i32) -> i32:
                return closure.call(ptr(state), index)

            return run

        @inline
        def invoke(body, index: i32) -> i32:
            closure = instantiate(body)
            run = indexed(closure)
            return run(closure.init(), index)

        def make(op):
            body = ast.parse("""
def visit(i: i32) -> i32:
    return x + op(i)
return invoke(visit, i32(5))
""").body
            fn = meta.func('indexed_caller', [('x', i32)], i32, body,
                           required_globals={'invoke': invoke, 'i32': i32, 'op': op})
            return meta.compile_generated(fn, autosuffix=True)

        a, b = make(double), make(inc)
        self.assertEqual([a(7), b(7), a(8)], [17, 13, 18])

    def test_inline_tile_captures_and_effect_providers(self):
        def make(width):
            @inline
            def tile(x: i32) -> i32:
                return x * width
            return tile

        a, b, c = (make(n) for n in (3, 5, 3))
        left, right, again = map(apply_to, (a, b, c))
        self.assertEqual(left._compile_suffix, again._compile_suffix)
        self.assertNotEqual(left._compile_suffix, right._compile_suffix)
        self.assertEqual([left(7), right(7), again(7)], [21, 35, 21])
        self.assertEqual([load(op, 2)() for op in (a, b, c)], [6, 10, 6])

    def test_factory_memoization_and_generated_identity(self):
        calls = []

        def factory(offset):
            @meta.compile_factory(autosuffix=True)
            def make(value):
                calls.append(value)
                return meta.func('computed', [], i32,
                                 [ast.Return(ast.Constant(offset + value))])

            return make

        make = factory(5)
        other = factory(3)
        a = make(1)
        self.assertIs(a, make(1))
        b = other(1)
        self.assertIs(a, other(3))
        self.assertEqual(calls, [1, 1, 3])
        self.assertEqual([a(), b()], [6, 4])

    def test_factory_artifact_with_effect(self):
        @meta.compile_factory(autosuffix=True)
        def make(offset):
            fn = meta.func('factory_read', [], i32, ast.parse(
                'return effect.factory_value + offset').body,
                required_globals={'effect': effect, 'offset': offset})
            return meta.artifact(fn)

        with effect(autosuffix=True, factory_value=5):
            a = make(2)
        with effect(autosuffix=True, factory_value=9):
            b = make(2)
        self.assertEqual(a._compile_suffix, b._compile_suffix)
        self.assertNotEqual(a._effect_suffix, b._effect_suffix)
        self.assertEqual([a(), b()], [7, 11])

    def test_call_target_and_artifact(self):
        first = apply_to(inc)
        second = apply_to(double)
        again = apply_to(inc)
        a, b = generate(3), generate(4)
        self.assertIs(a, generate(3))
        manager = a._binding.session.output_manager
        members = manager.get_group_wrappers(a._binding.group_key)
        self.assertEqual({m._original_name for m in members}, {'helper', 'primary'})
        self.assertEqual(first._actual_func_name, again._actual_func_name)
        self.assertNotEqual(first._actual_func_name, second._actual_func_name)
        self.assertEqual(first(5), 6)
        self.assertEqual(second(5), 10)
        self.assertEqual(again(5), 6)
        self.assertEqual(a(), 6)
        self.assertEqual(b(), 8)

    def test_same_named_callees_and_providers(self):
        def make(amount):
            @compile(autosuffix=True)
            def add(x: i32) -> i32:
                return x + amount

            return add

        a, b, c = (make(n) for n in (3, 9, 3))
        first, second, again = map(apply_to, (a, b, c))
        self.assertEqual(first._actual_func_name, again._actual_func_name)
        self.assertNotEqual(first._actual_func_name, second._actual_func_name)
        self.assertEqual([first(2), second(2), again(2)], [5, 11, 5])
        self.assertEqual([load(fn, 1)() for fn in (a, b, c)], [4, 10, 4])

    def test_generated_binding_can_shadow_artifact_helper(self):
        helper = meta.func('target', [], i32, ast.parse('return 9').body)

        def generate_with(value):
            fn = meta.func('shadow', [], i32, ast.parse('return target').body,
                           required_globals={'target': value})
            return meta.compile_artifact(meta.artifact(fn, helpers=(helper,)),
                                         autosuffix=True)

        a, b = generate_with(4), generate_with(8)
        self.assertNotEqual(a._compile_suffix, b._compile_suffix)
        self.assertEqual([a(), b()], [4, 8])

    def test_nested_scope_unwinds_after_exception(self):
        def read():
            @compile(autosuffix=True)
            def snapshot() -> i32:
                return effect.auto_snapshot

            return snapshot

        with effect(autosuffix=True, auto_snapshot=12):
            first = read()
            with self.assertRaises(ArithmeticError):
                with effect(autosuffix=True, auto_snapshot=17):
                    second = read()
                    raise ArithmeticError()
            again = read()

        self.assertEqual(first._actual_func_name, again._actual_func_name)
        self.assertEqual([first(), second(), again()], [12, 17, 12])

    def test_import_inherits_outer_provider(self):
        a = load(inc, 5)
        b = load(double, 5)
        c = load(double, 9)
        self.assertIs(a, load(inc, 5))
        self.assertEqual(a._compile_suffix, b._compile_suffix)
        self.assertEqual(b._compile_suffix, c._compile_suffix)
        self.assertEqual(len({a._effect_suffix, b._effect_suffix, c._effect_suffix}), 3)
        self.assertEqual(a(), 6)
        self.assertEqual(b(), 10)
        self.assertEqual(c(), 18)

    def test_effect_specialization(self):
        with CompileSession():
            effect.default(auto_number=7)

            @compile(autosuffix=True)
            def read_number() -> i32:
                return effect.auto_number

            with effect(auto_number=41, suffix='override'):
                specialized = read_number.get_effect_specialized(
                    'override', {'auto_number': 41})
            self.assertEqual(read_number._compile_suffix, specialized._compile_suffix)
            self.assertEqual(read_number(), 7)
            self.assertEqual(specialized(), 41)

    def test_global_changes_and_warm_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            def run(kernel, offset, seed):
                env = dict(os.environ, PC_BUILD_DIR=directory, PYTHONHASHSEED=str(seed))
                result = subprocess.run(
                    [sys.executable, __file__, 'worker', kernel, str(offset)],
                    env=env, capture_output=True, text=True, timeout=90)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                return json.loads(result.stdout.splitlines()[-1])

            first = run('inc', 1, 1)
            other = run('double', 1, 2)
            changed = run('double', 2, 3)
            for name, expected in (
                ('selected', [7, 11, 12]),
                ('imported', [2, 2, 4]),
                ('indirect', [6, 10, 10]),
                ('configured', [6, 6, 7]),
                ('type_size', [4, 4, 4]),
                ('word_size', [4, 4, 4]),
                ('adder', [6, 6, 7]),
                ('explicit', [6, 6, 7]),
                ('reader', [4, 6, 6]),
            ):
                with self.subTest(name=name):
                    results = [entry[name][1] for entry in (first, other, changed)]
                    self.assertEqual(results, expected)

            # Both inputs contribute to the selection and the imported effect.
            for name in ('selected', 'imported'):
                self.assertEqual(len({first[name][0], other[name][0], changed[name][0]}), 3)
            for name in ('indirect', 'reader'):
                self.assertNotEqual(first[name][0], other[name][0])
                self.assertEqual(other[name], changed[name])
            for name in ('configured', 'type_size', 'word_size', 'adder', 'explicit'):
                self.assertEqual(first[name], other[name])
                self.assertNotEqual(other[name][0], changed[name][0])
            self.assertEqual(first, run('inc', 1, 4))


if __name__ == '__main__':
    if sys.argv[1:2] == ['worker']:
        KERNEL = {'inc': inc, 'double': double}[sys.argv[2]]
        OFFSET = int(sys.argv[3])
        worker()
    else:
        unittest.main()
