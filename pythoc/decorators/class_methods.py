# -*- coding: utf-8 -*-
"""Class-body method support for decorated classes.

This module gives @compile (struct), @union and @enum decorated classes the
ability to declare methods directly inside the class body using a plain
``def f(...):`` form. Each such method is compiled exactly as if it had been
written outside the class with ``@compile`` and then attached as a class
attribute, mirroring the long-standing manual pattern used in
``pythoc/std/vector.py``.

Design summary
==============
* Methods do **not** receive a synthetic ``self`` -- the first parameter is a
  regular pythoc parameter, identical to today's manual pattern.
* Plain methods are compiled with an implicit class-qualified suffix. This
  gives ``A.make`` and ``B.make`` distinct native symbols while preserving the
  user-facing ``Cls.method(...)`` spelling. The enclosing class
  compile_suffix is included in that method suffix so generic factories (e.g.
  ``Vector(int)``) remain deduplicated per instantiation. A method may still
  be explicitly decorated with ``@compile(suffix=...)`` to override; such
  members are detected via ``_is_compiled`` and attached as-is.
* Non-function descriptors (``classmethod``/``staticmethod``/``property`` ...)
  are left alone so users keep their full Python-side flexibility.
* The class object itself is injected into the per-method symbol namespace so
  self-referential annotations such as ``ptr[_Vector]`` resolve correctly.
"""
from __future__ import annotations

import ast
import inspect
import textwrap
from typing import Any, Dict, List, Optional, Tuple

from ..logger import logger
from ..context import INHERIT_EFFECT_SUFFIX as _INHERIT_EFFECT_SUFFIX
from ..source import SourceLocation


def _is_class_callable(member) -> bool:
    """Accept native functions and compile-level inline continuations."""
    return (getattr(member, "_is_compiled", False)
            or getattr(member, "_pc_compile_level_callable", False))


def _read_class_source(source_cls):
    try:
        from ..utils.inspect_utils import get_indexed_class_ast, get_object_sourcelines
        class_ast, filename = get_indexed_class_ast(inspect.unwrap(source_cls))
        if class_ast is not None:
            return class_ast, (filename, 0)
        lines, start_line = get_object_sourcelines(source_cls)
        filename = inspect.getfile(source_cls)
    except (OSError, TypeError):
        return None, None

    source = textwrap.dedent(''.join(lines))
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as error:
        logger.error(error)

    if not tree.body or not isinstance(tree.body[0], ast.ClassDef):
        return None, None
    return tree.body[0], (filename, start_line - 1)


def extract_class_method_defs(source_cls, *, class_body=None) -> List[Tuple[str, ast.FunctionDef]]:
    """Return plain function definitions in class source order."""
    if class_body is None:
        class_ast, _ = _read_class_source(source_cls)
        class_body = class_ast.body if class_ast is not None else []
    return [(stmt.name, stmt) for stmt in class_body if isinstance(stmt, ast.FunctionDef)]


def attach_class_methods(
    target_cls,
    source_cls=None,
    class_compile_suffix: Optional[str] = None,
    captured_symbols: Optional[Dict[str, Any]] = None,
    effect_suffix=_INHERIT_EFFECT_SUFFIX,
    *,
    class_body=None,
) -> None:
    """Compile each plain-def method of ``source_cls`` and attach to ``target_cls``.

    Parameters
    ----------
    target_cls:
        The class object that will receive the compiled wrappers. For struct
        and union this is the same class that was decorated; for enum the
        decorator returns a freshly built class so ``target_cls`` differs from
        ``source_cls``.
    source_cls:
        The class whose source/dict the methods are read from. Defaults to
        ``target_cls``.
    class_compile_suffix:
        compile_suffix value to inherit on each method that is not already a
        compiled wrapper.
    captured_symbols:
        Symbols visible at class-decoration time (typically the factory's
        locals). Threaded into ``_compile_impl`` so that method annotations
        resolve closure-captured names. The class itself is added under its
        own ``__name__`` so self-referential annotations resolve.
    effect_suffix:
        The class decoration's resolved effect suffix. Other class decorators
        inherit the current definition context when this is omitted. Explicit
        None keeps a default binding.
    """
    if source_cls is None:
        source_cls = target_cls

    methods = extract_class_method_defs(source_cls, class_body=class_body)
    if not methods:
        return

    # Build the per-method symbol namespace once. The decorated class is
    # registered under its own name so methods may reference it (e.g.
    # ``ptr[_Vector]`` inside ``def push_back(...)``). We do not mutate the
    # caller's dict.
    method_symbols: Dict[str, Any] = dict(captured_symbols or {})
    self_types = {target_cls.__name__: target_cls,
                  source_cls.__name__: target_cls,
                  source_cls.__qualname__.rsplit('.', 1)[-1]: target_cls}
    method_symbols.update(self_types)

    # Imported lazily to avoid circular import at module load time.
    from .compile import _compile_impl
    if effect_suffix is _INHERIT_EFFECT_SUFFIX:
        from ..effect import get_current_effect_suffix
        effect_suffix = get_current_effect_suffix()

    attached: List[str] = []
    implicit_method_suffix = target_cls.__name__
    from ..utils.naming import normalize_suffix
    suffix = normalize_suffix(class_compile_suffix)
    if suffix:
        if suffix.identity == ('str', str(suffix)):
            implicit_method_suffix += '_' + suffix
        else:
            # A composite class suffix has a shortened display name. Carry its
            # full input into the method's native symbol and artifact checks.
            implicit_method_suffix = normalize_suffix((target_cls.__name__, suffix))

    for name, _ast_node in methods:
        member = source_cls.__dict__.get(name)
        if member is None:
            # Should not happen for AST-discovered methods, but be defensive.
            continue

        from ..type_resolver import TypeResolver
        annotations = getattr(member, '__annotations__', None)
        if annotations:
            member.__annotations__ = {
                parameter: (pc_type if isinstance(pc_type, str) else
                            TypeResolver.bind_type_references(pc_type, self_types=self_types))
                for parameter, pc_type in annotations.items()}

        # Already-compiled wrapper from an explicit @compile(...) on the
        # method: keep it verbatim, just make sure it lives on target_cls.
        if _is_class_callable(member):
            setattr(target_cls, name, member)
            attached.append(name)
            continue

        # Skip descriptors (classmethod/staticmethod/property/...). Anything
        # not a plain function falls through to its native Python behaviour.
        if not inspect.isfunction(member):
            continue

        wrapper = _compile_impl(
            member,
            SourceLocation(member.__code__.co_filename, member.__code__.co_firstlineno),
            compile_suffix=implicit_method_suffix,
            effect_suffix=effect_suffix,
            captured_symbols=method_symbols,
        )
        setattr(target_cls, name, wrapper)
        attached.append(name)

    if attached:
        logger.debug(
            f"attach_class_methods: {target_cls.__name__} <- {attached}"
        )


def lookup_class_method(decorated_cls, attr_name: str):
    """Return a class-attached compiled wrapper or ``None``.

    Decorated classes (struct/union/enum) treat field/variant access as their
    primary attribute protocol. When the requested name is not a field/variant,
    the protocol falls back here to surface methods attached by
    :func:`attach_class_methods` (or manually attached compiled functions, as
    in the legacy ``pythoc/std/vector.py`` ``api`` pattern). Returning ``None``
    lets the caller emit its own diagnostic if neither lookup succeeds.

    The struct/union internal ``handle_attribute`` is a classmethod bound to
    the unified type (e.g. ``StructType`` subclass) rather than to the user's
    Python class. ``_python_class`` is checked as a transparent redirect so
    callers do not need to special-case which class object they hold.
    """
    candidates = [decorated_cls]
    py_cls = getattr(decorated_cls, "_python_class", None)
    if py_cls is not None and py_cls is not decorated_cls:
        candidates.append(py_cls)

    for candidate in candidates:
        member = getattr(candidate, attr_name, None)
        if member is not None and _is_class_callable(member):
            return member
    return None


def wrap_class_method_as_python_value(member, node):
    """Wrap a compiled class-method wrapper as a python-value ValueRef.

    Centralised here so struct/union/enum dispatchers share the same fallback
    code. The returned ValueRef behaves like ``Cls.method`` from any other
    decoration path -- subsequent ``handle_call`` will use the wrapper's own
    ``handle_call`` protocol.
    """
    from ..valueref import wrap_value
    from ..builtin_entities.python_type import PythonType

    methods = getattr(node, '_definition_methods', None)
    if methods is not None:
        member = methods.value.get(member, member)
    py_type = PythonType.wrap(member, is_constant=True)
    return wrap_value(member, kind="python", type_hint=py_type)
