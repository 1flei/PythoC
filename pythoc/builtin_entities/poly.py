"""Type-directed overloading with refinement and enum dispatch in the caller.

    operation = poly(integer_impl, floating_impl)
    operation.append_template(make_impl)  # make_impl(T) receives a PythoC type
    operation(i32(1))   # direct target or checked refinement overload
    operation(value)    # enum payloads can select a target through ordinary match
"""
from __future__ import annotations

import ast
from copy import deepcopy
import inspect
import sys
from threading import RLock

from ..context import resolve_effect_suffix
from ..decorators.inline import _declared_inline_return_type, inline
from ..literal_protocol import get_sequence_elements
from ..logger import logger
from ..session import CompileSession
from ..source import SourceLocation
from ..type_converter import TypeConverter
from ..type_descriptor import (
    _callable_type, _missing_refinement_constraints, _refinement_chain,
    can_convert, format_type, same_type,
)
from ..type_id import get_type_id
from ..type_resolver import TypeResolver


def _type_ids(types):
    return tuple(get_type_id(t) for t in types)


def _type_list(types):
    return '(' + ', '.join(format_type(t) for t in types) + ')'


def _resolved_refinement_chain(pc_type):
    return _refinement_chain(TypeResolver.resolve_type(pc_type, required=False) or pc_type)


def _refinement_steps(known, source_base, layers, base):
    """Plan a checked promotion without changing ordinary type conversion."""
    if not same_type(source_base, base):
        return None

    known = list(known)
    steps = []
    for layer in reversed(layers):
        predicates, tags = _missing_refinement_constraints(known, (layer,))
        if tags:
            return None
        steps.append((layer, predicates))
        known.append(layer)
    return tuple(steps) if any(predicates for _, predicates in steps) else ()


def _return_type(target):
    if getattr(target, '_is_yield_generated', False):
        logger.error('poly yield functions require compile-time dispatch', exc_type=TypeError)
    if getattr(target, '_is_inline', False):
        return _declared_inline_return_type(target)
    return _callable_type(target).return_type


class _Template:
    def __init__(self, factory, node):
        try:
            self.signature = inspect.signature(factory)
        except (TypeError, ValueError):
            logger.error('poly.append_template requires a callable type factory with a '
                         'positional signature', node=node, exc_type=TypeError)
        self.name = getattr(factory, '__name__', type(factory).__name__)
        self.factory = factory
        self.lock = RLock()

    def select(self, arg_types, key, node):
        try:
            self.signature.bind(*arg_types)
        except TypeError:
            return None

        with self.lock:
            cache = CompileSession.current().meta_factory_cache.setdefault(self, {})
            cache_key = (key, resolve_effect_suffix())
            if cache_key in cache:
                return cache[cache_key]

            try:
                target = self.factory(*arg_types)
            except Exception as error:
                logger.error(error, node=node, template=f'{self.name}{_type_list(arg_types)}')
            if target is NotImplemented:
                target = None
            elif (not getattr(target, '_is_inline', False)
                  and not getattr(target, '_is_yield_generated', False)
                  and _callable_type(target) is None):
                logger.error(f'poly template {self.name}{_type_list(arg_types)} must return '
                             'a compiled or @inline function, or NotImplemented',
                             node=node, exc_type=TypeError)
            cache[cache_key] = target
            return target


class poly:
    """Overload by exact argument types, checked refinements or type factories.

    Refined overloads are tried newest first. An overload can take precedence
    over an exact signature only when it strengthens the supplied proofs.
    The fallback is an exact overload, a template, an overload for the
    underlying types, or enum payload dispatch, in that order.
    All branches of a runtime dispatch must declare the same result type.
    """

    def __init__(self, *compiled_funcs):
        self._funcs = list(compiled_funcs)
        self._templates = []
        node = logger.current_location() or SourceLocation.from_frame(sys._getframe(1))
        self._signatures(node)

        @inline(diagnose_at_call=True)
        def _call(*args):
            return self._select(args)(*args)

        self._call = _call
        self.handle_call = _call.handle_call
        self.defer_linear_transfer = _call.defer_linear_transfer

    def __pc_identity__(self):
        """Snapshot dispatch order without running or caching any template."""
        return tuple(self._funcs), tuple(t.factory for t in self._templates)

    def append(self, compiled_func):
        """Register a signature, including any refinement parameters."""
        node = logger.current_location() or SourceLocation.from_frame(sys._getframe(1))
        self._parameters(compiled_func, node)
        self._funcs.append(compiled_func)
        return self

    def append_template(self, factory):
        """Register factory(*argument_types), tried after overloads, newest first.

        Return a compiled, yield or inline implementation, or NotImplemented to decline.
        Factories specialize once per type tuple and effect suffix in a session.
        An inline implementation expands in the caller. A factory that defines a
        native function follows normal @compile timing and suffix rules.
        """
        node = logger.current_location() or SourceLocation.from_frame(sys._getframe(1))
        self._templates.append(_Template(factory, node))
        return self

    @staticmethod
    def _parameters(function, node):
        function_type = _callable_type(function)
        if function_type is None:
            logger.error('poly.append requires a compiled function with a concrete signature',
                         node=node, exc_type=TypeError)
        return tuple(function_type.param_types)

    def _signatures(self, node):
        """Project current authoritative type objects without maintaining a second index."""
        signatures = {}
        for function in reversed(self._funcs):
            params = self._parameters(function, node)
            signatures.setdefault(_type_ids(params), (function, params))
        return signatures

    def _lookup_template(self, arg_types, key, node):
        for template in reversed(self._templates):
            selected = template.select(arg_types, key, node)
            if selected is not None:
                return selected
        return None

    def _lookup(self, arg_types, signatures, node, *, allow_enum=False):
        key = _type_ids(arg_types)
        exact, _ = signatures.get(key, (None, ()))
        sources = tuple(_resolved_refinement_chain(t) for t in arg_types)
        has_proofs = any(layers for layers, _ in sources)

        guarded = []
        for signature, (target, params) in signatures.items():
            if signature == key or len(signature) != len(key):
                continue
            targets = tuple(_resolved_refinement_chain(t) for t in params)
            if not any(layers for layers, _ in targets):
                continue
            steps = tuple(
                () if actual == expected else _refinement_steps(*source, *parameter)
                for actual, expected, source, parameter in zip(key, signature, sources, targets)
            )
            if None in steps:
                continue
            if not any(steps):
                if exact is not None:
                    continue
                fallback = target
                break
            if exact is not None and has_proofs and any(
                    layers and not can_convert(parameter, source)
                    for (layers, _), parameter, source in zip(sources, params, arg_types)):
                continue
            guarded.append((target, steps))
        else:
            fallback = exact if exact is not None else self._lookup_template(arg_types, key, node)
            if fallback is None and has_proofs:
                base_key = _type_ids(base for _, base in sources)
                fallback, _ = signatures.get(base_key, (None, ()))
            if fallback is None and allow_enum:
                enum_indices = [
                    (index, arg_type) for index, arg_type in enumerate(arg_types)
                    if getattr(arg_type, '_is_enum', False)
                ]
                if enum_indices:
                    fallback = self._expand_enum(arg_types, enum_indices, signatures, node)

        if not guarded:
            return fallback
        if fallback is None:
            logger.error(f'poly refinement dispatch requires a fallback for {_type_list(arg_types)}',
                         node=node, exc_type=TypeError)
        return self._expand_refined(arg_types, guarded, fallback, node)

    def _select(self, argument_pack):
        """Inspect evaluated argument references without transferring their owners."""
        return self.resolve(*(
            TypeConverter.infer_default_pc_type_from_python(value.get_python_value())
            if value.is_python_value() else value.type_hint
            for value in get_sequence_elements(argument_pack)))

    # The selected ordinary call, rather than this metadata query, moves owners.
    _select.defer_linear_transfer = True

    def resolve(self, *arg_types):
        """Select the same target as a compiled call with these argument types."""
        node = logger.current_location() or SourceLocation.from_frame(sys._getframe(1))
        target = self._lookup(arg_types, self._signatures(node), node, allow_enum=True)
        if target is not None:
            return target
        raise TypeError(f'poly: no matching signature for {_type_list(arg_types)} '
                        'and no Enum argument for dynamic dispatch')

    @staticmethod
    def _expand_refined(arg_types, guarded, fallback, node):
        """Check predicates on formal bindings and form proofs in the selected branch."""
        from .. import meta

        return_type = _return_type(fallback)
        if return_type is inspect.Signature.empty:
            logger.error('poly refinement dispatch requires a return annotation on '
                         f'{fallback.__name__}', node=node, exc_type=TypeError)

        params = [(f'arg_{index}', arg_type) for index, arg_type in enumerate(arg_types)]
        globals_dict = {}
        body = []

        def call(function, arguments):
            name = f'_callee_{len(globals_dict)}'
            globals_dict[name] = function
            return ast.Call(func=ast.Name(id=name, ctx=ast.Load()),
                            args=deepcopy(arguments), keywords=[])

        for target, steps in guarded:
            result = _return_type(target)
            if not same_type(result, return_type):
                logger.error('poly refinement dispatch has inconsistent return types: '
                             f'{target.__name__} returns {format_type(result)}, '
                             f'but {fallback.__name__} returns {format_type(return_type)}',
                             node=node, exc_type=TypeError)

            checks = []
            arguments = []
            for (name, _), layers in zip(params, steps):
                argument = ast.Name(id=name, ctx=ast.Load())
                for layer, predicates in layers:
                    values = ([argument] if layer._base_type is not None else [
                        ast.Attribute(value=deepcopy(argument), attr=field, ctx=ast.Load())
                        for field in layer._param_names
                    ])
                    checks.extend(call(predicate, values) for predicate in predicates)
                    argument = call(layer, values)
                arguments.append(argument)
            test = checks[0] if len(checks) == 1 else ast.BoolOp(op=ast.And(), values=checks)
            body.append(ast.If(test=test, body=[ast.Return(value=call(target, arguments))],
                               orelse=[]))

        body.append(ast.Return(value=call(
            fallback, [ast.Name(id=name, ctx=ast.Load()) for name, _ in params])))
        return meta.inline_generated(meta.func(
            name='refinement_dispatch', params=params, return_type=return_type,
            body=body, required_globals=globals_dict,
        ))

    def _expand_enum(self, arg_types, enum_indices, signatures, node):
        """Build ordinary match/call syntax for expansion in the caller's CFG."""
        import itertools

        from .. import meta

        # Step 1: Validate all combinations are covered
        enum_classes = [enum_cls for _, enum_cls in enum_indices]

        # Get all variant types for each enum
        variants_per_enum = []
        for enum_cls in enum_classes:
            variants = []
            for vname, vtype, _ in enum_cls.get_variants():
                if vtype is None:
                    raise TypeError('poly dynamic dispatch requires a payload for every '
                                    f'variant; {enum_cls.__name__}.{vname} has none')
                variants.append((vname, vtype))
            variants_per_enum.append(variants)

        # Check all combinations and collect their native return types.
        missing_combinations = []
        return_types = []
        variant_combos = []

        for combo in itertools.product(*variants_per_enum):
            # Build expected signature
            expected_types = list(arg_types)
            for i, (enum_idx, _) in enumerate(enum_indices):
                _, variant_type = combo[i]
                expected_types[enum_idx] = variant_type

            target = self._lookup(expected_types, signatures, node)

            if target is None:
                variant_names = [vname for vname, _ in combo]
                missing_combinations.append((variant_names, expected_types))
            else:
                result = _return_type(target)
                if result is inspect.Signature.empty:
                    logger.error('poly enum dispatch requires a return annotation on '
                                 f'{target.__name__}{_type_list(expected_types)}',
                                 node=node, exc_type=TypeError)
                variant_combos.append((combo, target))
                return_types.append(result)

        if missing_combinations:
            error_msg = "poly: cannot expand dynamic dispatch - missing function overloads:\n"
            for variant_names, sig in missing_combinations:
                parameters = ', '.join(format_type(parameter) for parameter in sig)
                error_msg += f"  - Variants {variant_names}: ({parameters})\n"
            raise TypeError(error_msg)

        # Step 2: Validate all return types are the same
        if return_types:
            first_return_type = return_types[0]
            for rt in return_types[1:]:
                if get_type_id(rt) != get_type_id(first_return_type):
                    error_msg = (
                        f"poly: cannot expand dynamic dispatch - inconsistent return types:\n"
                        f"  Expected all overloads to return {format_type(first_return_type)}, "
                        f"but found {format_type(rt)}\n"
                    )
                    raise TypeError(error_msg)

        # Specialize ordinary native match code. Pattern extraction transfers
        # linear payloads through the same rules as handwritten ADT consumers.
        enum_by_index = dict(enum_indices)
        globals_dict = {}
        cases = []
        for case_index, (combo, target) in enumerate(variant_combos):
            patterns = []
            arguments = []
            variant_by_index = dict(zip(enum_by_index, combo))
            for index in range(len(arg_types)):
                if index not in enum_by_index:
                    arguments.append(ast.Name(id=f'arg_{index}', ctx=ast.Load()))
                    continue
                enum_name = f'_enum_{index}'
                globals_dict[enum_name] = enum_by_index[index]
                variant_name, _ = variant_by_index[index]
                payload_name = f'payload_{index}'
                patterns.append(ast.MatchSequence(patterns=[
                    ast.MatchValue(value=ast.Attribute(
                        value=ast.Name(id=enum_name, ctx=ast.Load()),
                        attr=variant_name, ctx=ast.Load())),
                    ast.MatchAs(name=payload_name),
                ]))
                arguments.append(ast.Name(id=payload_name, ctx=ast.Load()))

            target_name = f'_target_{case_index}'
            globals_dict[target_name] = target
            pattern = (patterns[0] if len(patterns) == 1
                       else ast.MatchSequence(patterns=patterns))
            cases.append(ast.match_case(pattern=pattern, guard=None, body=[
                ast.Return(value=ast.Call(
                    func=ast.Name(id=target_name, ctx=ast.Load()),
                    args=arguments, keywords=[])),
            ]))

        subjects = [ast.Name(id=f'arg_{index}', ctx=ast.Load())
                    for index in enum_by_index]
        subject = (subjects[0] if len(subjects) == 1
                   else ast.Tuple(elts=subjects, ctx=ast.Load()))
        body = [ast.Match(subject=subject, cases=cases)]
        generated = meta.func(
            name='dynamic_dispatch',
            params=[(f'arg_{index}', pc_type)
                    for index, pc_type in enumerate(arg_types)],
            return_type=first_return_type,
            body=body,
            required_globals=globals_dict,
            source_file=__file__,
        )
        return meta.inline_generated(generated)
