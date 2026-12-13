"""poly rejects incomplete dispatch plans before generating native code."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pythoc import effect, enum, f64, i32, func, inline, poly, refined, u32
from pythoc.logger import logger
from pythoc.type_converter import TypeConverter


@enum(i32)
class Number:
    Integer: i32
    Float: f64


@enum(i32)
class OptionalNumber:
    Integer: i32
    Absent: None


def overload(argument, result):
    return SimpleNamespace(_is_compiled=True, _func_info=SimpleNamespace(
        callable_pc_type=func[argument, result],
        param_names=['value'], param_type_hints={'value': argument},
        return_type_hint=result,
    ))


def call_with_enum(dispatch, enum_type):
    return dispatch.resolve(enum_type)


class PolyValidationTest(unittest.TestCase):
    def setUp(self):
        self.errors = patch.object(logger, 'raise_on_error', True)
        self.errors.start()
        self.addCleanup(self.errors.stop)

    def test_missing_payload_overload_is_rejected(self):
        dispatch = poly(overload(i32, i32))
        with self.assertRaisesRegex(TypeError, 'missing function overloads'):
            call_with_enum(dispatch, Number)

    def test_incompatible_returns_are_rejected(self):
        dispatch = poly(overload(i32, i32), overload(f64, f64))
        with self.assertRaisesRegex(TypeError, 'inconsistent return types'):
            call_with_enum(dispatch, Number)

    def test_payloadless_variant_cannot_fall_through_dispatch(self):
        dispatch = poly(overload(i32, i32))
        with self.assertRaisesRegex(TypeError, 'requires a payload'):
            call_with_enum(dispatch, OptionalNumber)

    def test_forward_signature_refreshes_after_completion(self):
        from pythoc import ptr
        from pythoc.forward_ref import mark_type_defined
        from pythoc.session import CompileSession
        with CompileSession():
            function = overload(ptr['PolyLateType'], i32)
            dispatch = poly(function)
            mark_type_defined('PolyLateType', i32)
            self.assertIs(dispatch.resolve(ptr[i32]), function)

    def test_invalid_append_does_not_change_dispatcher(self):
        function = overload(i32, i32)
        dispatch = poly(function)
        with self.assertRaises(TypeError):
            dispatch.append(object())
        self.assertEqual(dispatch._funcs, [function])

    def test_refinement_tag_requires_an_existing_proof(self):
        checked = refined[i32, 'checked']
        checked_twice = refined[i32, 'checked', 'extra']
        plain = overload(i32, i32)
        guarded = overload(checked, i32)
        dispatch = poly(plain, guarded)
        self.assertIs(dispatch.resolve(i32), plain)
        self.assertIs(dispatch.resolve(checked), guarded)
        self.assertIs(dispatch.resolve(checked_twice), guarded)

    def test_template_for_actual_type_precedes_erasing_existing_proof(self):
        checked = refined[i32, 'checked']
        plain = overload(i32, i32)
        dispatch = poly(plain)
        self.assertIs(dispatch.resolve(checked), plain)
        explicit_proof = overload(checked, i32)
        dispatch.append_template(lambda T: explicit_proof if T is checked else NotImplemented)
        self.assertIs(dispatch.resolve(checked), explicit_proof)

    def test_refinement_guard_does_not_widen_the_base_type(self):
        def positive(value: i32):
            return value > 0

        dispatch = poly(overload(refined[positive], i32))
        with self.assertRaisesRegex(TypeError, 'no matching signature for'):
            dispatch.resolve(u32)

    def test_exact_overloads_win_before_and_after_template_instantiation(self):
        explicit = overload(i32, i32)
        generic = overload(f64, f64)
        seen = []

        def factory(T):
            seen.append(T)
            return generic

        dispatch = poly(explicit).append_template(factory)
        self.assertIs(dispatch.resolve(i32), explicit)
        self.assertIs(dispatch.resolve(f64), generic)
        self.assertIs(dispatch.resolve(f64), generic)
        replacement = overload(f64, i32)
        self.assertIs(dispatch.append(replacement).resolve(f64), replacement)
        self.assertEqual(seen, [f64])

    def test_templates_try_compatible_arity_then_latest_first(self):
        default = overload(i32, i32)
        newer = overload(i32, u32)
        dispatch = poly().append_template(lambda T: default)
        self.assertIs(dispatch.resolve(i32), default)
        dispatch.append_template(lambda T: newer if T is i32 else NotImplemented)
        dispatch.append_template(lambda A, B: self.fail('wrong arity'))
        self.assertIs(dispatch.resolve(i32), newer)
        dispatch.append_template(lambda T: NotImplemented)
        self.assertIs(dispatch.resolve(i32), newer)

    def test_factory_cache_belongs_to_session_and_effect(self):
        from pythoc.session import CompileSession
        dispatch = poly().append_template(lambda T: overload(T, T))
        with CompileSession():
            original = dispatch.resolve(i32)
            with effect(poly_mode=object(), suffix='other'):
                other = dispatch.resolve(i32)
                self.assertIs(dispatch.resolve(i32), other)
            self.assertIsNot(other, original)
            self.assertIs(dispatch.resolve(i32), original)
        with CompileSession():
            self.assertIsNot(dispatch.resolve(i32), original)

    def test_invalid_template_is_diagnosed_without_trying_older_factories(self):
        dispatch = poly().append_template(lambda T: self.fail('shadowed template'))
        with self.assertRaisesRegex(TypeError, 'callable type factory'):
            dispatch.append_template(None)
        dispatch.append_template(lambda T: None)
        with self.assertRaisesRegex(TypeError, 'poly template.*i32.*compiled or @inline'):
            dispatch.resolve(i32)
        dispatch.append_template(lambda T: func[T, T])
        with self.assertRaisesRegex(TypeError, 'must return a compiled or @inline function'):
            dispatch.resolve(i32)

        def broken(T):
            raise TypeError('inside the factory')

        dispatch.append_template(broken)
        with self.assertRaisesRegex(TypeError, 'inside the factory'):
            dispatch.resolve(i32)

    def test_unannotated_inline_result_needs_a_type_only_for_enum_dispatch(self):
        @inline
        def increment(x):
            return x + 1

        dispatch = poly().append_template(lambda T: NotImplemented if T is Number else increment)
        self.assertIs(dispatch.resolve(i32), increment)
        with self.assertRaisesRegex(TypeError, 'return annotation.*increment'):
            dispatch.resolve(Number)

    def test_whole_enum_lookup_precedes_payload_expansion(self):
        whole = overload(Number, i32)
        payload = overload(i32, i32)
        dispatch = poly(payload).append_template(lambda T: whole if T is Number else payload)
        self.assertIs(dispatch.resolve(Number), whole)
        replacement = overload(Number, f64)
        self.assertIs(dispatch.append(replacement).resolve(Number), replacement)

    def test_declined_or_inconsistent_payload_template_is_rejected(self):
        dispatch = poly(overload(i32, i32)).append_template(lambda T: NotImplemented)
        with self.assertRaisesRegex(TypeError, "Variants.*Float.*f64"):
            dispatch.resolve(Number)
        dispatch.append_template(lambda T: overload(f64, f64) if T is f64 else NotImplemented)
        with self.assertRaisesRegex(TypeError, 'inconsistent return types'):
            dispatch.resolve(Number)

    def test_call_protocol_is_the_inline_entry_protocol(self):
        dispatch = poly(overload(i32, i32))
        self.assertIs(dispatch.handle_call, dispatch._call.handle_call)
        self.assertEqual(dispatch.defer_linear_transfer,
                         dispatch._call.defer_linear_transfer)

    def test_std_poly_import_fails(self):
        with self.assertRaises(ModuleNotFoundError) as error:
            from pythoc.std.poly import Poly  # noqa: F401
        self.assertEqual(error.exception.name, 'pythoc.std.poly')

        with self.assertRaises(ImportError):
            from pythoc.std import poly as std_poly  # noqa: F401

    def test_selection_reads_the_argument_carrier_directly(self):
        from llvmlite import ir
        from pythoc.builtin_entities.pc_tuple import create_pc_tuple_type
        from pythoc.valueref import wrap_value

        function = overload(i32, i32)
        dispatch = poly(function)
        value = wrap_value(ir.Constant(ir.IntType(32), 7), kind='value', type_hint=i32)
        arguments = create_pc_tuple_type([value])
        self.assertIs(dispatch._select(arguments), function)

    def test_literal_selection_uses_the_shared_default_type_rule(self):
        from pythoc.builtin_entities.pc_tuple import create_pc_tuple_type
        from pythoc.valueref import wrap_python_constant

        function = overload(u32, i32)
        dispatch = poly(function)
        arguments = create_pc_tuple_type([wrap_python_constant(7)])
        with patch.object(TypeConverter, 'infer_default_pc_type_from_python',
                          return_value=u32) as infer_type:
            self.assertIs(dispatch._select(arguments), function)
        infer_type.assert_called_once_with(7)


if __name__ == '__main__':
    unittest.main()
