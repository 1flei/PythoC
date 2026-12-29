"""
Factory decorators for compile-time code generation.

This module provides @meta.factory and @meta.compile_factory which
turn Python functions into compile-time factories. Factory inputs are
structurally normalized into compile suffixes for caching and
specialization

Example::

    @meta.compile_factory
    def make_adder(offset):
        return meta.func(
            name="adder",
            params=[("x", i32)],
            return_type=i32,
            body=[ast.Return(value=ast.BinOp(
                left=ast.Name(id='x', ctx=ast.Load()),
                op=ast.Add(),
                right=ast.Constant(value=offset),
            ))],
        )

    add_10 = make_adder(10)
    add_20 = make_adder(20)
"""

import ast
import inspect
import sys
from functools import wraps
from typing import Any, Dict, Optional

from .normalize import normalize_factory_key
from .generated import GeneratedFunction, MetaArtifact
from .compile_api import compile_ast, compile_generated, compile_artifact


def factory(func=None, *, cache=True):
    """Decorator: wrapped function returns GeneratedFunction or MetaArtifact.

    The decorated function becomes a factory callable. Each call with
    different arguments produces a new GeneratedFunction or MetaArtifact.

    If cache=True (default), results are cached by normalized factory key
    so the same arguments always return the same object.

    Args:
        func: The factory function (when used as bare decorator).
        cache: Whether to cache factory results (default True).

    Returns:
        A factory callable.

    Example::

        @meta.factory
        def make_doubler(ty):
            return meta.func(
                name="doubler",
                params=[("x", ty)],
                return_type=ty,
                body=[...],
            )

        gf = make_doubler(i32)  # GeneratedFunction
    """
    def decorator(f):
        _cache = {} if cache else None

        @wraps(f)
        def wrapper(*args, **kwargs):
            if _cache is not None:
                key = normalize_factory_key(*args, **kwargs)
                if key in _cache:
                    return _cache[key]

            result = f(*args, **kwargs)

            if not isinstance(result, (GeneratedFunction, MetaArtifact)):
                raise TypeError(
                    "@meta.factory function must return GeneratedFunction or "
                    "MetaArtifact, got {}".format(type(result).__name__)
                )

            if _cache is not None:
                _cache[key] = result

            return result

        wrapper._is_meta_factory = True
        wrapper._factory_func = f
        wrapper._factory_cache = _cache
        return wrapper

    if func is None:
        return decorator
    return decorator(func)


def compile_factory(func=None, *, cache=True, suffix=None, attrs=None, autosuffix=False):
    """Decorator: wrapped function returns GeneratedFunction/MetaArtifact,
    which is immediately compiled. Returns compiled wrapper.

    The decorated function becomes a factory callable that directly
    returns compiled wrappers. Factory inputs are structurally normalized
    into compile suffixes for specialization.

    If cache=True (default), compiled wrappers are cached by factory key
    so the same arguments always return the same compiled function.

    Args:
        func: The factory function (when used as bare decorator).
        cache: Whether to cache compiled results (default True).
        suffix: Additional user-provided suffix for specialization.
        autosuffix: Specialize on the generated definitions. With cache=True
            the factory must still be deterministic for its arguments and effect.
        attrs: LLVM function-level attributes to apply.

    Returns:
        A factory callable that returns compiled wrappers.

    Example::

        @meta.compile_factory
        def make_adder(offset):
            return meta.func(
                name="adder",
                params=[("x", i32)],
                return_type=i32,
                body=[...],
            )

        add_10 = make_adder(10)   # compiled wrapper
        add_20 = make_adder(20)   # different compiled wrapper
        add_10b = make_adder(10)  # same as add_10 (cached)
    """
    if autosuffix:
        from ..autosuffix import check_options, factory_inputs
        from ..source import SourceLocation

        check_options(suffix, SourceLocation.from_frame(sys._getframe(1)))

    def decorator(f):
        from ..context import resolve_effect_suffix, validate_effect_context
        from ..decorators.visible import definition_names, get_all_accessible_symbols
        from ..session import CompileSession

        caller_file = inspect.getfile(f)
        definition_globals = get_all_accessible_symbols(
            f, include_builtins=True, names=definition_names(f))

        @wraps(f)
        def wrapper(*args, **kwargs):
            session = CompileSession.current()
            effect_suffix = resolve_effect_suffix()
            validate_effect_context(effect_suffix)
            results = session.meta_factory_cache.setdefault(wrapper, {}) if cache else {}
            if autosuffix:
                memo_key = factory_inputs(args, kwargs, SourceLocation.from_frame(sys._getframe(1)))
                combined_suffix = None
            else:
                factory_suffix = normalize_factory_key(*args, **kwargs)
                combined_suffix = f"{suffix}_{factory_suffix}" if suffix else factory_suffix
                memo_key = combined_suffix

            key = (memo_key, effect_suffix)
            if key in results:
                return results[key]

            # Call the user function to get GeneratedFunction or MetaArtifact
            result = f(*args, **kwargs)

            functions = ((result,) if isinstance(result, GeneratedFunction)
                         else (*result.helpers, result.primary)
                         if isinstance(result, MetaArtifact) else ())
            syntax = ast.Module(body=[
                item.to_func_def() if isinstance(item, GeneratedFunction) else item
                for item in functions], type_ignores=[])
            caller_globals = get_all_accessible_symbols(
                f, include_builtins=True, names=definition_names(f, syntax),
                captured_symbols=definition_globals)

            # Compile based on result type
            if isinstance(result, GeneratedFunction):
                compile_result = compile_generated
            elif isinstance(result, MetaArtifact):
                compile_result = compile_artifact
            else:
                raise TypeError(
                    "@meta.compile_factory function must return "
                    "GeneratedFunction or MetaArtifact, got {}".format(
                        type(result).__name__
                    )
                )

            compiled = compile_result(
                result, user_globals=caller_globals, suffix=combined_suffix,
                autosuffix=autosuffix, source_file=caller_file, attrs=attrs,
                effect_suffix=effect_suffix)

            # Cache the compiled wrapper
            if cache:
                results[key] = compiled

            return compiled

        wrapper._is_meta_compile_factory = True
        wrapper._factory_func = f
        return wrapper

    if func is None:
        return decorator
    return decorator(func)
