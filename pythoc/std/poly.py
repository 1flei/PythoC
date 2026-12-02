"""Type-directed overloading with enum dispatch expanded in the caller.

    operation = Poly(integer_impl, floating_impl)
    operation.append_template(make_impl)  # make_impl(T) receives a PythoC type
    operation(i32(1))   # direct native target
    operation(value)    # enum payloads select a target through ordinary match
"""
from __future__ import annotations

import ast
import inspect
import sys
from threading import RLock

from pythoc import inline, meta
from pythoc.context import resolve_effect_suffix
from pythoc.decorators.inline import _declared_inline_return_type
from pythoc.literal_protocol import get_sequence_elements
from pythoc.logger import logger
from pythoc.session import CompileSession
from pythoc.source import SourceLocation, _diagnose_expansion_at_call
from pythoc.type_converter import TypeConverter
from pythoc.type_descriptor import _callable_type, format_type
from pythoc.type_id import get_type_id


def _type_ids(types):
    return tuple(get_type_id(t) for t in types)


def _type_list(types):
    return '(' + ', '.join(format_type(t) for t in types) + ')'


class _Template:
    def __init__(self, factory, node):
        try:
            self.signature = inspect.signature(factory)
        except (TypeError, ValueError):
            logger.error('Poly.append_template requires a callable type factory with a '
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
            elif not getattr(target, '_is_inline', False) and _callable_type(target) is None:
                logger.error(f'Poly template {self.name}{_type_list(arg_types)} must return '
                             'a compiled or @inline function, or NotImplemented',
                             node=node, exc_type=TypeError)
            cache[cache_key] = target
            return target


class Poly:
    """Select an exact overload, then a type factory, then dispatch enum payloads.

    Each enum payload combination follows the same overload and template rules.
    All branches of a runtime match must declare the same result type.
    """
    
    def __init__(self, *compiled_funcs):
        self._funcs = list(compiled_funcs)
        self._templates = []
        node = logger.current_location() or SourceLocation.from_frame(sys._getframe(1))
        self._signatures(node)

        @inline
        @_diagnose_expansion_at_call
        def _call(*args):
            return self._select(args)(*args)

        self._call = _call
        self.handle_call = _call.handle_call
        self.defer_linear_transfer = _call.defer_linear_transfer

    def append(self, compiled_func):
        """Add an exact overload. The latest registration of a signature wins."""
        node = logger.current_location() or SourceLocation.from_frame(sys._getframe(1))
        self._exact_signature(compiled_func, node)
        self._funcs.append(compiled_func)
        return self

    def append_template(self, factory):
        """Register factory(*argument_types), tried after exact overloads, newest first.

        Return a compiled or inline implementation, or NotImplemented to decline.
        A factory can return a parametric specialization by calling it with just
        its compile-time arguments, for example `lambda T: increment(T)`.
        Factories specialize once per type tuple and effect suffix in a session.
        An inline implementation expands in the caller. A factory that defines a
        native function follows normal @compile timing and suffix rules.
        """
        node = logger.current_location() or SourceLocation.from_frame(sys._getframe(1))
        self._templates.append(_Template(factory, node))
        return self

    @staticmethod
    def _exact_signature(function, node):
        function_type = _callable_type(function)
        if function_type is None:
            logger.error('Poly.append requires a compiled function with a concrete signature',
                         node=node, exc_type=TypeError)
        return _type_ids(function_type.param_types), function

    def _signatures(self, node):
        """Project current authoritative type objects without maintaining a second index."""
        return dict(self._exact_signature(function, node) for function in self._funcs)

    def _lookup(self, arg_types, signatures, node):
        key = _type_ids(arg_types)
        if key in signatures:
            return signatures[key]
        for template in reversed(self._templates):
            selected = template.select(arg_types, key, node)
            if selected is not None:
                return selected
        return None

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
        signatures = self._signatures(node)
        target = self._lookup(arg_types, signatures, node)
        if target is not None:
            return target
        
        # Find all enum arguments
        enum_indices = []
        for i, arg_type in enumerate(arg_types):
            if isinstance(arg_type, type) and getattr(arg_type, 'is_enum_type', lambda: False)():
                enum_indices.append((i, arg_type))
        
        if not enum_indices:
            parameters = ', '.join(format_type(arg) for arg in arg_types)
            raise TypeError(f'Poly: no matching signature for ({parameters}) '
                            'and no Enum argument for dynamic dispatch')
        
        return self._expand_enum(arg_types, enum_indices, signatures, node)

    def _expand_enum(self, arg_types, enum_indices, signatures, node):
        """Build ordinary match/call syntax for expansion in the caller's CFG."""
        import itertools

        # Step 1: Validate all combinations are covered
        enum_classes = [enum_cls for _, enum_cls in enum_indices]
        
        # Get all variant types for each enum
        variants_per_enum = []
        for enum_cls in enum_classes:
            variants = []
            for vname, vtype, _ in enum_cls.get_variants():
                if vtype is None:
                    raise TypeError('Poly dynamic dispatch requires a payload for every '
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
                result = (_declared_inline_return_type(target)
                          if getattr(target, '_is_inline', False) else _callable_type(target).return_type)
                if result is inspect.Signature.empty:
                    logger.error('Poly enum dispatch requires a return annotation on '
                                 f'{target.__name__}{_type_list(expected_types)}',
                                 node=node, exc_type=TypeError)
                variant_combos.append((combo, target))
                return_types.append(result)
        
        if missing_combinations:
            error_msg = "Poly: cannot expand dynamic dispatch - missing function overloads:\n"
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
                        f"Poly: cannot expand dynamic dispatch - inconsistent return types:\n"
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
