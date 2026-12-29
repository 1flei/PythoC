"""Automatic suffixes use a closed set of definition-time inputs."""

import ast
import json
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import cache, wraps
import tempfile
import unittest
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

from pythoc import (
    autosuffix, compile, config, effect, enum, extern, i32, i64, inline, meta,
    nullptr, poly, ptr, refined, sizeof, struct, union,
)
from pythoc.effect import get_current_effect_suffix
from pythoc.logger import logger
from pythoc.session import CompileSession
from pythoc.type_descriptor import type_key
from pythoc.utils.naming import NormalizedSuffix, normalize_suffix
from pythoc.valueref import ValueRef, wrap_python_constant


class Config:
    offset = 1


@dataclass(frozen=True)
class TileSpec:
    width: int
    options: object = field(default=None, compare=False)


UNKNOWN = Config()
OFFSET = 7


def make_kernel(value):
    @compile(autosuffix=True)
    def kernel(x: i32) -> i32:
        return x + value

    return kernel


def suffix(fn):
    return fn._binding.compile_suffix


class AutoSuffixTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        directory = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(config.override(build_dir=directory))
        stack.enter_context(patch.object(logger, 'raise_on_error', True))
        stack.enter_context(CompileSession())

    def test_can_specialize_checks_current_bindings_without_compiling(self):
        from llvmlite import ir

        class Word(i32):
            @classmethod
            def __pc_identity__(cls):
                return ('test', 'word', 1)

        class Local(Word):
            pass

        class Invalid(i32):
            @classmethod
            def __pc_identity__(cls):
                return object()

        cycle = []
        cycle.append(cycle)
        runtime = ValueRef('value', ir.Constant(ir.IntType(32), 1), i32)
        stable = (None, False, 0, nullptr, NotImplemented, ptr[Word],
                  TileSpec(4), wrap_python_constant(3), normalize_suffix('label'))
        unsupported = (UNKNOWN, cycle, runtime, ptr[Local], Invalid,
                       normalize_suffix(object()), TileSpec(4, UNKNOWN))

        with patch.object(logger, 'raise_on_error', False), patch.object(logger, '_log') as log:
            self.assertTrue(autosuffix.can_specialize(stable))
            for item in unsupported:
                with self.subTest(kind=type(item).__name__):
                    self.assertFalse(autosuffix.can_specialize({'nested': [item]}))
            log.assert_not_called()
        manager = CompileSession.current().output_manager
        self.assertFalse(manager and manager._all_groups)
        with self.assertRaisesRegex(TypeError, 'value.*unsupported binding'):
            make_kernel(UNKNOWN)

    def test_can_specialize_uses_registered_and_nested_projections(self):
        class Configured:
            def __pc_identity__(self):
                return UNKNOWN

        class External:
            pass

        @autosuffix.register(External)
        def identity(item):
            return item.options

        item = External()
        self.assertFalse(autosuffix.can_specialize(item))
        item.options = [1]
        self.assertTrue(autosuffix.can_specialize(item))
        item.options.append(Configured())
        self.assertFalse(autosuffix.can_specialize(item))
        item.options = item
        self.assertFalse(autosuffix.can_specialize(item))

    def test_can_specialize_keeps_diagnostics_local_to_the_query(self):
        from concurrent.futures import ThreadPoolExecutor

        seen = []

        def compile_invalid():
            with self.assertRaisesRegex(TypeError, 'unsupported binding'):
                autosuffix.factory_inputs((UNKNOWN,), {}, None)
            seen.append(True)

        class Provider:
            def __pc_identity__(self):
                with ThreadPoolExecutor(1) as pool:
                    pool.submit(compile_invalid).result()
                return autosuffix.can_specialize(UNKNOWN), UNKNOWN

        with patch.object(logger, '_log') as log:
            self.assertFalse(autosuffix.can_specialize(Provider()))
            self.assertEqual(seen, [True])
            log.assert_called_once()

    def test_stable_values_and_exact_types(self):
        values = (1, True, 1.0, '1', b'1', (1,), [1], {0: 1}, i32(1), i64(1))
        keys = [suffix(make_kernel(value)) for value in values]
        self.assertEqual(len(set(keys)), len(values))
        self.assertEqual(suffix(make_kernel([1])), keys[6])
        self.assertNotEqual(suffix(make_kernel(-0.0)), suffix(make_kernel(0.0)))
        self.assertNotEqual(suffix(make_kernel([ptr[i32]])), suffix(make_kernel([ptr[i64]])))

    def test_null_and_template_sentinels_are_distinct_constants(self):
        values = (nullptr, NotImplemented, None, 0)
        self.assertEqual(len({suffix(make_kernel(v)) for v in values}), len(values))
        self.assertEqual(suffix(make_kernel(nullptr)), suffix(make_kernel(nullptr)))

    def test_callable_suffix_preserves_the_specialization(self):
        first, other, again = map(make_kernel, (1, 2, 1))
        for wrap in (lambda f: f, lambda f: (f,)):
            left, right, repeat = (normalize_suffix(wrap(f)) for f in (first, other, again))
            self.assertEqual(left, repeat)
            self.assertEqual(left.identity, repeat.identity)
            self.assertNotEqual(left, right)
            self.assertNotEqual(left.identity, right.identity)

    def test_poly_projects_dispatch_order_without_running_templates(self):
        first, second = make_kernel(1), make_kernel(2)

        def template(target):
            def select(T):
                if T is i32:
                    return target
                return NotImplemented

            return select

        def key(op):
            return suffix(make_kernel(op))

        op = poly(first)
        original = key(op)
        op.append(second)
        self.assertNotEqual(original, key(op))
        self.assertEqual(key(op), key(poly(first, second)))
        self.assertNotEqual(key(op), key(poly(second, first)))
        a, b = template(first), template(second)
        self.assertNotEqual(key(poly().append_template(a).append_template(b)),
                            key(poly().append_template(b).append_template(a)))
        self.assertEqual(key(poly().append_template(a)),
                         key(poly().append_template(template(first))))

        def fail(T):
            raise AssertionError('template executed during projection')

        key(poly().append_template(fail))
        with self.assertRaisesRegex(TypeError, 'process-local'):
            @compile(suffix=object())
            def opaque(x: i32) -> i32:
                return x

            key(poly(first, opaque))

    def test_type_graph_shares_subgraphs_and_keeps_root_order(self):
        def key(*types):
            return suffix(make_kernel(types))

        label = 'unique_proof_tag'
        leaf = refined[i32, label]
        pair = struct[leaf, ptr[leaf]]
        first = key(leaf, pair, ptr[leaf])
        self.assertEqual(json.dumps(first.identity).count(label), 1)
        self.assertEqual(first, key(leaf, pair, ptr[leaf]))
        self.assertNotEqual(first, key(pair, leaf, ptr[leaf]))
        self.assertNotEqual(first, key(leaf, pair, ptr[i32]))
        with self.assertRaisesRegex(TypeError, 'process-local'):
            key(leaf, pair, refined[i32, lambda x: x > 0])

    def test_large_type_graph_is_lossless_under_a_short_name_collision(self):
        tag = 'proof-' * 10000
        a, b = refined[i32, tag + 'a'], refined[i32, tag + 'b']
        with patch('pythoc.autosuffix._digest', return_value='1' * 64):
            first = suffix(make_kernel([a, ptr[a]]))
            self.assertLess(len(json.dumps(first.identity)), len(tag) // 4)
            self.assertEqual(first.identity, suffix(make_kernel([a, ptr[a]])).identity)
            with self.assertRaisesRegex(TypeError, 'Artifact filename collision'):
                make_kernel([b, ptr[b]])

    def test_custom_projection_and_type_identity(self):
        class Settings:
            def __init__(self, offset):
                self.offset = offset
                self.unused = UNKNOWN

            def __pc_identity__(self):
                return {'offset': self.offset}

        class Different(Settings):
            pass

        first = suffix(make_kernel(Settings(1)))
        self.assertEqual(first, suffix(make_kernel(Settings(1))))
        self.assertNotEqual(first, suffix(make_kernel(Settings(2))))
        self.assertNotEqual(first, suffix(make_kernel(Different(1))))
        self.assertNotEqual(first, suffix(make_kernel({'offset': 1})))
        with self.assertRaisesRegex(TypeError, 'value.identity.offset.*Config'):
            make_kernel(Settings(UNKNOWN))

    def test_old_projection_protocol_is_not_consulted(self):
        class Legacy:
            def __pc_autosuffix__(self):
                raise AssertionError('legacy projection was called')

        with self.assertRaisesRegex(TypeError, 'unsupported binding.*__pc_identity__'):
            make_kernel(Legacy())

    def test_scalar_identity_uses_the_native_graph(self):
        class Word(i32):
            @classmethod
            def __pc_identity__(cls):
                return ('vendor', 'word', 1)

        class Alias(i32):
            @classmethod
            def __pc_identity__(cls):
                return ('vendor', 'word', 1)

        class Undeclared(Word):
            pass

        self.assertEqual(suffix(make_kernel(Word)), suffix(make_kernel(Alias)))
        self.assertEqual(suffix(make_kernel(ptr[Word])), suffix(make_kernel(ptr[Alias])))
        with self.assertRaisesRegex(TypeError, 'process-local'):
            make_kernel(ptr[Undeclared])

    def test_custom_projection_in_mixed_container(self):
        class Item:
            def __pc_identity__(self):
                return 1

        first = make_kernel((i32, Item()))
        second = make_kernel((i32, Item()))
        self.assertEqual(suffix(first), suffix(second))

    def test_class_provider_and_instance_have_separate_identities(self):
        class Provider:
            @classmethod
            def __pc_identity__(cls):
                return 1

        with effect(autosuffix=True, executor=Provider):
            label = get_current_effect_suffix()
        with effect(autosuffix=True, executor=Provider()):
            self.assertNotEqual(label, get_current_effect_suffix())

    def test_registration_overrides_method_only_when_opted_in(self):
        class Settings:
            offset = 42

            def __pc_identity__(self):
                raise AssertionError('registered callback takes precedence')

        calls = []

        @autosuffix.register(Settings)
        def key(settings):
            calls.append(settings)
            return 42

        settings = Settings()

        @compile(suffix='manual_settings')
        def manual(x: i32) -> i32:
            return x + settings.offset

        self.assertEqual(suffix(manual), 'manual_settings')
        self.assertFalse(calls)
        make_kernel(settings)
        self.assertEqual(calls, [settings])

    def test_external_projection_exact_type_and_errors(self):
        class ThirdParty:
            pass

        class Derived(ThirdParty):
            pass

        @autosuffix.register(ThirdParty)
        def describe(value):
            return (i32, 5)

        first = suffix(make_kernel(ThirdParty()))
        self.assertEqual(first, suffix(make_kernel(ThirdParty())))
        with self.assertRaisesRegex(TypeError, 'Derived.*unsupported'):
            make_kernel(Derived())
        with self.assertRaisesRegex(TypeError, 'already registered'):
            autosuffix.register(ThirdParty)(describe)
        with self.assertRaisesRegex(TypeError, 'expects a type'):
            autosuffix.register(5)

    def test_reserved_projection_types(self):
        for cls in (type(None), bool, int, float, str, bytes, tuple, list, dict,
                    type, FunctionType, SimpleNamespace, i32, type(effect), NormalizedSuffix):
            with self.subTest(cls=cls), self.assertRaisesRegex(TypeError, 'reserved'):
                autosuffix.register(cls)

        class Coordinates(tuple):
            pass

        @autosuffix.register(Coordinates)
        def project(coords):
            return sorted(coords)

        self.assertEqual(suffix(make_kernel(Coordinates((1, 2)))),
                         suffix(make_kernel(Coordinates((2, 1)))))
        self.assertNotEqual(suffix(make_kernel((1, 2))), suffix(make_kernel((2, 1))))

    def test_nested_suffix_uses_full_stable_identity(self):
        one = NormalizedSuffix('short', ('str', 'one'))
        two = NormalizedSuffix('short', ('str', 'two'))
        self.assertNotEqual(suffix(make_kernel((one, 'call'))),
                            suffix(make_kernel((two, 'call'))))
        with self.assertRaisesRegex(TypeError, 'process-local'):
            make_kernel((normalize_suffix(object()), 'call'))

    def test_decorated_class_identity_is_separate_from_type_equality(self):
        def left(decorate):
            @decorate
            class Provider:
                word: i32

            return Provider

        def right(decorate):
            @decorate
            class Provider:
                word: i32

            return Provider

        for decorate in (compile, union, enum):
            with self.subTest(decorate=decorate):
                a, b = left(decorate), right(decorate)
                self.assertEqual(type_key(a), type_key(b))
                self.assertNotEqual(suffix(make_kernel(a)), suffix(make_kernel(b)))
                self.assertEqual(suffix(make_kernel(a)), suffix(make_kernel(left(decorate))))

    def test_decorated_class_projection_preserves_suffix_and_cycle_guard(self):
        def make(decorate, width):
            @decorate(suffix=width)
            class Provider:
                word: i32

                @classmethod
                def __pc_identity__(cls):
                    return 'same'

            return Provider

        for decorate in (compile, union, enum):
            with self.subTest(decorate=decorate):
                self.assertNotEqual(suffix(make_kernel(make(decorate, 1))),
                                    suffix(make_kernel(make(decorate, 2))))

                @decorate
                class Recursive:
                    word: i32

                    @classmethod
                    def __pc_identity__(cls):
                        return cls

                with self.assertRaisesRegex(TypeError, 'cyclic binding'):
                    make_kernel(Recursive)

    def test_extern_attrs_are_unordered_only_in_the_declaration(self):
        def make(attrs):
            @extern(name='abs', attrs=attrs)
            def magnitude(x: i32) -> i32:
                pass

            return suffix(make_kernel(magnitude))

        attrs = {'nounwind', 'readnone'}
        self.assertEqual(make(attrs), make(['readnone', 'nounwind']))
        self.assertEqual(make(attrs), make(iter(['readnone', 'nounwind', 'readnone'])))
        self.assertNotEqual(make(attrs), make({'nounwind'}))
        with self.assertRaisesRegex(TypeError, 'set.*unsupported'):
            make_kernel(attrs)

    def test_projection_cycles_and_failure_do_not_leak_effect_scope(self):
        class Recursive:
            def __pc_identity__(self):
                return [self]

        class Broken:
            def __pc_identity__(self):
                raise ValueError('missing version')

        with self.assertRaisesRegex(TypeError, 'cyclic binding'):
            make_kernel(Recursive())
        with self.assertRaisesRegex(TypeError, 'provider.*missing version'):
            with effect(provider=Broken(), autosuffix=True):
                self.fail('invalid projection accepted')
        self.assertIsNone(get_current_effect_suffix())

    def test_complete_frozen_record_in_inline_definition(self):
        def tile(spec):
            @inline
            def apply(x: i32) -> i32:
                return x + spec.width

            return suffix(make_kernel(apply))

        first = tile(TileSpec(4))
        self.assertEqual(first, tile(TileSpec(4)))
        self.assertNotEqual(first, tile(TileSpec(8)))
        self.assertNotEqual(first, tile(TileSpec(4, 1)))
        with self.assertRaisesRegex(TypeError, 'value.spec.options.*Config'):
            tile(TileSpec(4, UNKNOWN))

    def test_undeclared_record_state_is_rejected(self):
        spec = TileSpec(4)
        object.__setattr__(spec, 'hidden', 1)
        with self.assertRaisesRegex(TypeError, 'undeclared dataclass state'):
            make_kernel(spec)

    def test_bound_constants_keep_the_whitelist_and_reject_runtime_values(self):
        from llvmlite import ir

        first = suffix(make_kernel(wrap_python_constant(1)))
        self.assertEqual(first, suffix(make_kernel(wrap_python_constant(1))))
        self.assertNotEqual(first, suffix(make_kernel(wrap_python_constant(2))))
        with self.assertRaisesRegex(TypeError, 'Config.*unsupported'):
            make_kernel(wrap_python_constant(UNKNOWN))
        with self.assertRaisesRegex(TypeError, 'runtime value'):
            make_kernel(ValueRef('value', ir.Constant(ir.IntType(32), 1), i32))

    def test_native_defaults_use_evaluated_values(self):
        calls = []

        def make(value):
            def default():
                calls.append(value)
                return value

            @compile(autosuffix=True)
            def add(x: i32, y: i32 = default()) -> i32:
                return x + y

            return suffix(add)

        first = make(1)
        self.assertEqual(first, make(1))
        self.assertNotEqual(first, make(2))
        self.assertNotEqual(first, make(True))
        self.assertEqual(calls, [1, 1, 2, True])
        with self.assertRaisesRegex(TypeError, 'defaults.y.*Config'):
            make(UNKNOWN)

    def test_yield_identity_uses_definition_time_bindings_and_suffix(self):
        def make(label):
            @compile(suffix=label)
            def items() -> i32:
                yield OFFSET

            return items

        items = make('first')
        first = suffix(make_kernel(items))
        self.assertEqual(first, suffix(make_kernel(make('first'))))
        self.assertNotEqual(first, suffix(make_kernel(make('second'))))
        with patch.dict(globals(), OFFSET=17):
            self.assertEqual(first, suffix(make_kernel(items)))
            self.assertNotEqual(first, suffix(make_kernel(make('first'))))

    def test_inline_defaults_and_definition_time_globals(self):
        def make(n):
            @inline
            def apply(x: i32, *, amount=n) -> i32:
                return x + OFFSET + amount

            return apply

        op = make(3)
        first = suffix(make_kernel(op))
        self.assertNotEqual(first, suffix(make_kernel(make(8))))
        with patch.dict(globals(), OFFSET=17):
            self.assertEqual(first, suffix(make_kernel(op)))
            self.assertNotEqual(first, suffix(make_kernel(make(3))))

    def test_generated_inline_preserves_distinct_parameter_bindings(self):
        def make(T):
            fn = meta.func('pair', [('x', i32), ('y', T)], i32, ast.parse('return x').body)
            return suffix(make_kernel(meta.inline_generated(fn)))

        self.assertEqual(make(i32), make(i32))
        self.assertNotEqual(make(i32), make(i64))

    def test_python_wrapper_closure_and_defaults(self):
        def factory(x):
            return x

        def wrap(step, n):
            @wraps(factory)
            def wrapped(x, *, extra=n):
                return factory(x) + step + extra
            return suffix(make_kernel(cache(wrapped)))

        first = wrap(1, 2)
        self.assertEqual(first, wrap(1, 2))
        self.assertNotEqual(first, wrap(2, 2))
        self.assertNotEqual(first, wrap(1, 3))

    def test_nested_factory_dependencies_checked_without_execution(self):
        def factory():
            @inline
            def apply(x: i32) -> i32:
                return x + UNKNOWN.offset
            return apply

        @inline
        def outer(x: i32) -> i32:
            return factory()(x)

        with self.assertRaisesRegex(TypeError, 'value.factory.UNKNOWN.*Config'):
            make_kernel(outer)

    def test_recursive_container_through_callable_fails_cleanly(self):
        values = []

        def get():
            return values[0]

        values.append(get)
        with self.assertRaisesRegex(TypeError, 'cyclic binding'):
            make_kernel(get)

    def test_complete_containers_and_shared_references(self):
        shared = [1]
        self.assertEqual(suffix(make_kernel([shared, shared])), suffix(make_kernel([[1], [1]])))
        first = suffix(make_kernel({'x': 1, 'y': 2}))
        self.assertNotEqual(first, suffix(make_kernel({'y': 2, 'x': 1})))
        self.assertNotEqual(first, suffix(make_kernel({'x': 1, 'y': 3})))
        with self.assertRaisesRegex(TypeError, 'value.hidden.*Config'):
            make_kernel(SimpleNamespace(offset=5, hidden=UNKNOWN))

    def test_unsupported_object_hooks_are_not_executed(self):
        class Opaque:
            def fail(self, *args):
                raise AssertionError('Unexpected user hook')

            __hash__ = __repr__ = __getattr__ = fail

        with self.assertRaisesRegex(TypeError, 'value.*Opaque'):
            make_kernel(Opaque())

    def test_quoted_local_annotation(self):
        def make(T):
            @compile(autosuffix=True)
            def typed() -> i32:
                local: 'T' = 1
                return i32(local)

            return typed

        self.assertNotEqual(suffix(make(i32)), suffix(make(i64)))

    def test_meta_signature_options_and_rename(self):
        syntax = ast.parse('def named(x): return x').body[0]

        def make(T=i32, **options):
            return meta.compile_ast(syntax, param_types={'x': T}, return_type=T,
                                    autosuffix=True, **options)

        first = suffix(make())
        self.assertNotEqual(first, suffix(make(i64)))
        self.assertNotEqual(first, suffix(make(name='renamed')))
        self.assertNotEqual(first, suffix(make(attrs={'nounwind'})))
        self.assertEqual(first, suffix(make()))
        self.assertEqual(syntax.name, 'named')

    def test_unresolved_binding_is_rejected(self):
        syntax = ast.parse('def resolve(): return missing').body[0]
        with self.assertRaisesRegex(TypeError, 'missing.*unresolved'):
            meta.compile_ast(syntax, return_type=i32, autosuffix=True)

    def test_referenced_globals_and_signature(self):
        def make(T):
            @compile(autosuffix=True)
            def width(x: T) -> T:
                return x + OFFSET

            return width

        original = suffix(make(i32))
        self.assertNotEqual(original, suffix(make(i64)))
        with patch.dict(globals(), OFFSET=12):
            self.assertNotEqual(original, suffix(make(i32)))
        self.assertEqual(original, suffix(make(i32)))

    def test_local_names_do_not_capture_outer_objects(self):
        def make(x, tmp, unused):
            @compile(autosuffix=True)
            def plus(x: i32) -> i32:
                tmp: i32 = x + 1
                return tmp

            return plus

        first = make(UNKNOWN, UNKNOWN, UNKNOWN)
        second = make(None, 42, None)
        self.assertEqual(suffix(first), suffix(second))

    def test_reject_opaque_inputs_at_any_depth(self):
        cyclic = []
        cyclic.append(cyclic)
        for value in (UNKNOWN, object(), lambda: 1, ast, [UNKNOWN], {'x': UNKNOWN}, cyclic):
            with self.subTest(kind=type(value)), self.assertRaisesRegex(
                    TypeError, 'autosuffix.*value.*explicit suffix'):
                make_kernel(value)
        with self.assertRaisesRegex(TypeError, 'UNKNOWN.*Config.*explicit suffix'):
            @compile(autosuffix=True)
            def unsupported() -> i32:
                return UNKNOWN.offset

        @compile(suffix='manual')
        def supported() -> i32:
            return UNKNOWN.offset

        self.assertEqual(suffix(supported), 'manual')

    def test_short_suffix_collision_does_not_reuse_artifact(self):
        with patch('pythoc.autosuffix._digest', return_value='f' * 64):
            make_kernel(1)
            with self.assertRaisesRegex(TypeError, 'Artifact filename collision'):
                make_kernel(2)

    def test_explicit_and_default_suffix_skip_automatic_projection(self):
        with patch('pythoc.autosuffix.definition_key', side_effect=AssertionError):
            @compile
            def plain() -> i32:
                return UNKNOWN.offset

            @compile(autosuffix=False, suffix='known')
            def named() -> i32:
                return UNKNOWN.offset

            self.assertIsNone(suffix(plain))
            self.assertEqual(suffix(named), 'known')

    def test_options_are_exclusive(self):
        with self.assertRaisesRegex(TypeError, 'autosuffix.*suffix'):
            compile(autosuffix=True, suffix='manual')
        fn = meta.func('f', [], i32, [ast.Return(ast.Constant(1))])
        with self.assertRaisesRegex(TypeError, 'autosuffix.*group_key'):
            meta.compile_generated(fn, autosuffix=True, group_key=(__file__, None, None, None))
        with self.assertRaisesRegex(TypeError, 'autosuffix.*class'):
            @compile(autosuffix=True)
            class Record:
                field: i32

        with self.assertRaisesRegex(TypeError, 'autosuffix.*yield'):
            @compile(autosuffix=True)
            def items() -> i32:
                yield 1

    def test_extern_and_builtin_identity(self):
        @extern(name='first')
        def first(x: i32) -> i32:
            pass

        @extern(name='second')
        def second(x: i32) -> i32:
            pass

        def make(op):
            @compile(autosuffix=True)
            def run(x: i32) -> i32:
                return op(x) + i32(sizeof(i32))

            return run

        self.assertNotEqual(suffix(make(first)), suffix(make(second)))
        self.assertEqual(suffix(make(first)), suffix(make(first)))

    def test_factory_rejects_opaque_parameters_before_invocation(self):
        with self.assertRaisesRegex(TypeError, 'autosuffix.*suffix'):
            meta.compile_factory(suffix='fixed', autosuffix=True)

        @meta.compile_factory(autosuffix=True)
        def make(config):
            self.fail('unsupported argument accepted')

        with self.assertRaisesRegex(TypeError, 'factory arguments.*Config'):
            make(UNKNOWN)

    def test_generated_inputs_and_unused_globals(self):
        def make(n, value, **extra):
            fn = meta.func('generated', [], i32, ast.parse(f'return {n} + offset').body,
                           required_globals={'offset': value, **extra})
            return meta.compile_generated(fn, autosuffix=True)

        first = make(1, 2)
        self.assertIs(first, make(1, 2, unused=UNKNOWN))
        self.assertNotEqual(suffix(first), suffix(make(1, 3)))
        self.assertNotEqual(suffix(first), suffix(make(2, 2)))
        with self.assertRaisesRegex(TypeError, 'offset.*Config'):
            make(1, UNKNOWN)

    def test_effect_replay_keeps_compile_suffix(self):
        effect.default(auto_value=7)

        def make():
            fn = meta.func('read_effect', [], i32, ast.parse('return effect.auto_value').body,
                           required_globals={'effect': effect})
            return meta.compile_generated(fn, autosuffix=True)

        base = make()
        replay = base.get_effect_specialized('changed', {'auto_value': 11})
        with effect(auto_value=11, suffix='changed'):
            direct = make()
        self.assertIs(replay, direct)
        self.assertEqual(suffix(base), suffix(direct))
        self.assertNotEqual(base._binding.group_key, direct._binding.group_key)

    def test_effect_binding_names_order_types_and_values(self):
        def label(**kw):
            with effect(autosuffix=True, **kw):
                return get_current_effect_suffix()

        first = label(server=3, client=4)
        self.assertEqual(first, label(client=4, server=3))
        self.assertNotEqual(first, label(server=4, client=3))
        self.assertNotEqual(first, label(server=3, backup=4))
        self.assertNotEqual(label(flag=True), label(flag=1))
        self.assertIsNone(get_current_effect_suffix())

    def test_effect_reusable_scope_and_inheritance(self):
        scope = effect(autosuffix=True, inner=1)
        labels = []
        for outer in ('first', 'second', 'first'):
            with effect(outer=UNKNOWN, suffix=outer):
                with scope:
                    labels.append(get_current_effect_suffix())
                self.assertEqual(get_current_effect_suffix(), outer)
        self.assertNotEqual(labels[0], labels[1])
        self.assertEqual(labels[0], labels[2])

    def test_shadowed_effect_does_not_depend_on_outer_value(self):
        def label(number):
            with effect(autosuffix=True, number=number):
                with effect(autosuffix=True, number=42):
                    return get_current_effect_suffix()

        self.assertEqual(label(1), label(2))

    def test_failed_effect_context_leaves_no_bindings(self):
        namespace = SimpleNamespace(bad=UNKNOWN)
        with effect(number=1, suffix='outer'):
            with self.assertRaisesRegex(TypeError, 'autosuffix.*provider.*Config'):
                with effect(autosuffix=True, provider=namespace):
                    self.fail('invalid provider accepted')
            self.assertEqual(get_current_effect_suffix(), 'outer')
            with self.assertRaisesRegex(TypeError, 'autosuffix.*suffix'):
                with effect(autosuffix=True, suffix='manual', number=2):
                    self.fail('conflicting suffix accepted')
            self.assertEqual(get_current_effect_suffix(), 'outer')
        self.assertIsNone(get_current_effect_suffix())

    def test_equivalent_effect_providers_reuse_one_definition(self):
        def make():
            with effect(provider=SimpleNamespace(value=i32(7)), autosuffix=True):
                return meta.compile_ast(
                    ast.parse('def get(): return effect.provider.value').body[0],
                    return_type=i32, user_globals={'effect': effect}, autosuffix=True)

        self.assertIs(make(), make())

    def test_pinned_effect_does_not_capture_ignored_override(self):
        effect.pinned = 4
        with effect(autosuffix=True, pinned=UNKNOWN, other=5):
            key = get_current_effect_suffix()
        with effect(autosuffix=True, other=5):
            self.assertEqual(key, get_current_effect_suffix())

    def test_function_and_effect_suffix_are_independent(self):
        def make(n, value):
            with effect(number=n, autosuffix=True):
                @compile(autosuffix=True)
                def add() -> i32:
                    return effect.number + value

                return add

        a, b, c = make(1, 2), make(2, 2), make(2, 3)
        self.assertEqual(suffix(a), suffix(b))
        self.assertNotEqual(suffix(b), suffix(c))
        self.assertNotEqual(a._effect_suffix, b._effect_suffix)
        self.assertEqual(b._effect_suffix, c._effect_suffix)

    def test_unsupported_in_helper_rejected_before_registration(self):
        a = meta.func('valid_helper', [], i32, ast.parse('return 7').body)
        b = meta.func('bad_primary', [], i32, ast.parse('return provider.offset').body,
                      required_globals={'provider': UNKNOWN})
        with self.assertRaisesRegex(TypeError, 'provider.*Config'):
            meta.compile_artifact(meta.artifact(b, helpers=(a,)), autosuffix=True)
        manager = CompileSession.current().output_manager
        self.assertFalse(manager and manager._all_groups)

    def test_bound_values_in_generated_ast(self):
        from pythoc._pc_intrinsics import _bound_value_expression

        def create(value):
            fn = meta.func('bound', [], i32, [ast.Return(_bound_value_expression(value))])
            return meta.compile_generated(fn, autosuffix=True)

        self.assertNotEqual(suffix(create(1)), suffix(create(2)))
        with self.assertRaisesRegex(TypeError, 'bound value.*Config'):
            create(UNKNOWN)

    def test_process_local_callee_identity_is_rejected(self):
        @compile(suffix=object())
        def opaque_kernel(x: i32) -> i32:
            return x

        with self.assertRaisesRegex(TypeError, 'opaque_kernel.*process-local'):
            @compile(autosuffix=True)
            def caller(x: i32) -> i32:
                return opaque_kernel(x)

    def test_different_definitions_with_the_same_name(self):
        def make(flag):
            if flag:
                @compile(autosuffix=True)
                def branch(x: i32) -> i32:
                    return x + 1
            else:
                @compile(autosuffix=True)
                def branch(x: i32) -> i32:
                    return x - 1
            return branch

        self.assertNotEqual(suffix(make(True)), suffix(make(False)))


if __name__ == '__main__':
    unittest.main()
