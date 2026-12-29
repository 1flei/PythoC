"""Deterministic, opt-in specialization of native definitions.

Implement __pc_identity__(self) or use @register(SomeType) for external
Python objects. Return a stable description of all state affecting generated
code, e.g. (self.width, self.kernel). The result uses the same rules as any
other capture. The concrete type is included automatically. Projections must
be deterministic, side-effect free and valid through compilation.
"""

import ast
import base64
import builtins
import copy
import hashlib
import inspect
import json
import struct
import sys
import zlib
from dataclasses import fields, is_dataclass
from functools import _lru_cache_wrapper, cache
from types import BuiltinFunctionType, FunctionType, SimpleNamespace
from typing import NamedTuple

from ._inline._intrinsics import _PC_INTRINSICS
from ._inline.definition_bindings import (
    _UNBOUND, bind_definition, materialize_definition_symbols,
)
from .builtin_entities import get_builtin_entity, nullptr, pc_literal
from .builtin_entities.base import _is_type_like
from .context import FunctionBindingState
from .decorators.extern import ExternFunctionWrapper, ExternGlobal
from .decorators.visible import definition_names, get_closure_variables
from .effect import EffectNamespace, _callable_metadata, effect
from .logger import logger
from .source import SourceLocation, set_ast_source
from .type_descriptor import (
    RegistrationTypeCache, atom, has_process_local_identity, specialization_key,
    type_key as type_key,
)
from .type_resolver import TypeResolver
from .utils.inspect_utils import get_function_source_with_inspect
from .utils.naming import AutomaticEffectSuffix, AutomaticSuffix, NormalizedSuffix
from .valueref import ValueRef


_projections = {}

# These exact types have built-in rules. In particular, tuples and dicts also
# encode compiler-owned signatures, factory arguments and extern declarations.
_RESERVED = frozenset((
    type(None), type(NotImplemented), bool, int, str, bytes, float, tuple, list,
    dict, SimpleNamespace, type, FunctionType, BuiltinFunctionType, _lru_cache_wrapper,
))


def can_specialize(value) -> bool:
    """Return whether value can be captured by autosuffix=True right now.

    Uses the same recursive projection as compilation, including registered
    callbacks and __pc_identity__ methods. Pass a tuple to check several
    bindings together. Unsupported or process-local inputs return False
    without emitting a diagnostic. This does not compile a function, check
    its other captures, or guarantee that mutable inputs will stay unchanged.
    """
    return logger._probe(_binding_key, value, 'value', None, _Projection())


def register(cls):
    """Register a process-wide autosuffix projection for an exact Python type.

    The callback receives one instance and takes precedence over its
    __pc_identity__ method. PythoC-owned types and built-in projections are
    reserved. Use a domain-specific subclass or wrapper for container semantics.
    """
    node = SourceLocation.from_frame(sys._getframe(1))
    if not isinstance(cls, type):
        logger.error('autosuffix.register expects a type', node=node, exc_type=TypeError)
    if (cls in _RESERVED or _is_type_like(cls) or issubclass(cls, NormalizedSuffix)
            or (cls.__module__ or '').partition('.')[0] == 'pythoc'):
        logger.error(f'{cls.__qualname__} has a reserved autosuffix identity',
                     node=node, exc_type=TypeError)

    def decorate(project):
        if not callable(project):
            logger.error('autosuffix projection must be callable', node=node, exc_type=TypeError)
        if cls in _projections:
            logger.error(f'autosuffix projection already registered for {cls.__qualname__}',
                         node=node, exc_type=TypeError)
        _projections[cls] = project
        return project

    return decorate


class _Definition(NamedTuple):
    name: str
    body: object
    signature: tuple
    bindings: tuple
    literals: tuple
    options: tuple
    types: tuple


def check_options(suffix, node, *, group_key=None):
    if suffix is not None or group_key is not None:
        logger.error('autosuffix=True cannot be combined with suffix or group_key',
                     node=node, exc_type=TypeError)


def _reject(name, value, node, reason='unsupported binding'):
    logger.error(
        f"autosuffix cannot specialize '{name}' ({type(value).__name__}): "
        f"{reason}. Use an explicit suffix=... instead of autosuffix=True",
        node=node, exc_type=TypeError)


def _encode(key):
    return json.dumps(key, separators=(',', ':'), ensure_ascii=True).encode('ascii')


def _digest(key):
    return hashlib.sha256(_encode(key)).hexdigest()


def _stable_key(key, name, value, node):
    # Type graphs and explicit specializations may contain process-local
    # opaque atoms. They must never become persistent automatic suffixes.
    if has_process_local_identity(key):
        _reject(name, value, node, 'process-local identity')
    return key


class _Projection:
    """Share a single type graph across all bindings of one specialization."""

    def __init__(self, active=None):
        self.active = set() if active is None else active
        self.types = RegistrationTypeCache()

    def reference(self, value, name, node):
        start = len(self.types.heads)
        reference = self.types.reference(value)
        _stable_key(self.types.heads[start:], name, value, node)
        return reference

    def graph(self):
        if not self.types.heads:
            return ()
        key = self.types.references_key()
        # Refinement tags can themselves contain entire factory identities.
        # Retain the full graph for collision checks, even for large keys.
        wire = _encode(key)
        if len(wire) >= 4096:
            return ('graph-zlib', base64.b64encode(zlib.compress(wire)).decode('ascii'))
        return key


def _function_key(func, name, node, projection):
    """Project the definition that runs at compile time, without calling it."""
    owner = func
    if hasattr(func, '_yield_func_obj'):
        # Project the producer and the bindings used for expansion. The
        # placeholder itself is shared compiler code.
        kind = 'yield'
        owner = func._yield_func_obj
        syntax = func._original_ast
        symbols = dict(func._yield_callee_globals)
        signature = (func._pc_call_signature,
                     func._compile_suffix, func._effect_suffix)
    elif getattr(func, '_is_inline', False):
        kind = 'inline'
        syntax = func._func_ast
        symbols = func._definition_globals()
        signature = func._pc_call_signature
    else:
        kind = 'python'
        # Inspect the actual implementation, including a decorator's closure.
        # Inspecting the callable directly would follow __wrapped__ instead.
        try:
            syntax = ast.parse(get_function_source_with_inspect(func.__code__)).body[0]
        except (OSError, SyntaxError, IndexError):
            _reject(name, func, node, 'source unavailable')
        if not isinstance(syntax, ast.FunctionDef) or syntax.name != func.__code__.co_name:
            _reject(name, func, node, 'expected a named function definition')
        set_ast_source(syntax, (func.__code__.co_filename, func.__code__.co_firstlineno - 1))
        symbols = {key: func.__globals__[key] for key in definition_names(func, syntax)
                   if key in func.__globals__}
        symbols.update(get_closure_variables(func))
        signature = (func.__defaults__, func.__kwdefaults__)

    if kind != 'python':
        syntax, values = materialize_definition_symbols(syntax, symbols)
        symbols.update(values)
    recursive = {key for key, value in symbols.items() if value is func}
    key = definition_key(syntax, symbols, signature, None, None, members=recursive,
                         active=projection.active, prefix=name + '.')
    return (kind, owner.__module__, owner.__qualname__, _digest(key))


def _binding_key(value, name, node, projection):
    """Closed set of supported inputs. Never fall back to hash, repr or id."""
    kind = type(value)
    if value is None or kind in (bool, int, str, bytes):
        return atom(value)
    if value is nullptr:
        return ('nullptr',)
    if value is NotImplemented:
        return ('NotImplemented',)
    if kind is float:
        return ('float64', struct.pack('>d', value).hex())
    if isinstance(value, NormalizedSuffix):
        return ('suffix', _stable_key(value.identity, name, value, node))
    if value is effect:
        return ('effect',)
    if kind is EffectNamespace:
        return ('effect-namespace', value._name, value._get_suffix())
    if value is _PC_INTRINSICS:
        return ('intrinsics',)
    if value is sys.modules['pythoc'] or value is sys.modules.get('pythoc.meta'):
        return ('namespace', value.__name__)
    if isinstance(value, type) and get_builtin_entity(value.__name__) is value:
        return ('builtin-entity', value.__name__)
    if kind in (type, BuiltinFunctionType) and vars(builtins).get(value.__name__) is value:
        return ('builtin', value.__name__)
    if id(value) in projection.active:
        _reject(name, value, node, 'cyclic binding')
    projection.active.add(id(value))
    try:
        return _compound_key(value, name, node, projection)
    finally:
        projection.active.remove(id(value))


def _project(value, project, name, node, projection):
    try:
        key = project(value) if project is not None else value.__pc_identity__()
    except Exception as error:
        if logger.is_reported(error):
            logger.error(error, node=node)
        _reject(name, value, node, f'custom projection failed: {error}')
    return _binding_key(key, name + '.identity', node, projection)


def _compound_key(value, name, node, projection):
    """Project recursive bindings under a shared cycle guard."""
    kind = type(value)
    if kind is ValueRef:
        # Inline defaults and unrolled loop elements are bound before lowering.
        if not value.is_python_value():
            _reject(name, value, node, 'runtime value')
        return ('pyconst', _binding_key(value.get_python_value(), name, node, projection))
    if _is_type_like(value):
        key = projection.reference(value, name, node)
        # A decorated class can supply operations as well as a native type.
        # Preserve the structural type key and distinguish Python declarations
        # without changing type equality or inspecting arbitrary class members.
        if isinstance(value, type) and '_compile_suffix' in vars(value):
            suffix = _binding_key(value._compile_suffix, name, node, projection)
            owner = (value.__module__, value.__qualname__, suffix)
            if inspect.getattr_static(value, '__pc_identity__', _UNBOUND) is not _UNBOUND:
                return ('pc-class', owner, key, _project(value, None, name, node, projection))
            return ('pc-class', owner, key)
        return ('pc-type', key)
    if value is cache:
        return ('functools.cache',)
    if kind is FunctionType or isinstance(value, type):
        module = value.__module__
        if module and module.partition('.')[0] == 'pythoc':
            owner = sys.modules.get(module)
            if owner and vars(owner).get(value.__name__) is value:
                return ('pythoc', module, value.__name__)
    if kind is pc_literal and value._symbol_origin is None and value._value_loader is None:
        return ('literal', _binding_key(value._pc_type, name, node, projection),
                _binding_key(value._value, name, node, projection))
    if kind is ExternFunctionWrapper:
        config = value.config.copy()
        if config.get('attrs') is not None:
            config['attrs'] = tuple(sorted(config['attrs']))
        decl = (value.c_name, value.lib, value.calling_convention, config,
                value.native_abi.identity if value.native_abi else None,
                value.param_types, value.return_type)
        return ('extern', _binding_key(decl, name, node, projection))
    if kind is ExternGlobal:
        decl = (value.c_name, value.lib, value.pc_type, value.weak,
                value.visibility, value._internal)
        return ('extern-global', _binding_key(decl, name, node, projection))
    binding = _callable_metadata(value).get('_binding')
    if isinstance(binding, FunctionBindingState) and binding.registration_identity is not None:
        key = _stable_key(specialization_key(value), name, value, node)
        return ('compiled', _digest(key))
    project = _projections.get(kind)
    if (project is not None or
            inspect.getattr_static(value, '__pc_identity__', _UNBOUND) is not _UNBOUND):
        cls = value if isinstance(value, type) else kind
        return ('custom', cls.__module__, cls.__qualname__, cls is value,
                _project(value, project, name, node, projection))
    if kind is FunctionType:
        return _function_key(value, name, node, projection)
    if kind is _lru_cache_wrapper:
        return ('cached', _binding_key(value.__wrapped__, name, node, projection))
    if is_dataclass(kind) and kind.__dataclass_params__.frozen:
        owner = sys.modules.get(kind.__module__)
        if not owner or vars(owner).get(kind.__name__) is not kind:
            _reject(name, value, node, 'expected a module-level frozen dataclass')
        members = fields(kind)
        if set(getattr(value, '__dict__', ())).difference(field.name for field in members):
            _reject(name, value, node, 'undeclared dataclass state')
        return ('record', kind.__module__, kind.__qualname__, tuple(
            (field.name, _binding_key(getattr(value, field.name),
                                      f'{name}.{field.name}', node, projection))
            for field in members))

    # Python iteration order can affect compile-time expansion.
    if kind in (dict, SimpleNamespace):
        items = vars(value) if kind is SimpleNamespace else value
        pairs = []
        for index, (key, item) in enumerate(items.items()):
            path = f'{name}.{key}' if type(key) is str else f'{name}[{index}]'
            pairs.append((_binding_key(key, f'{name}.key', node, projection),
                          _binding_key(item, path, node, projection)))
        return (kind.__name__, tuple(pairs))
    if kind in (tuple, list):
        return (kind.__name__, tuple(
            _binding_key(item, f'{name}[{index}]', node, projection)
            for index, item in enumerate(value)))
    _reject(name, value, node,
            'unsupported binding. Define __pc_identity__() or use pythoc.autosuffix.register')


def definition_key(syntax, symbols, params, result, attrs, *, defaults=None, origin=None,
                   linkage=None, visibility=None, native_abi=None, members=(),
                   active=None, prefix=''):
    """Capture lexical inputs before mangling. Artifact references are internal."""
    projection = _Projection(active)
    prepared = copy.deepcopy(syntax)
    prepared.decorator_list = []
    for node in ast.walk(prepared):
        if isinstance(node, ast.AnnAssign):
            node.annotation = TypeResolver.annotation_expression(node.annotation)
    bound = bind_definition(prepared, symbols, copy_syntax=False)
    inputs = {}
    literals = []
    for node in ast.walk(bound.syntax):
        symbol = getattr(node, '_definition_symbol', None)
        if symbol is not None and symbol.name not in inputs:
            name = symbol.name
            if name in members or (name == syntax.name and symbol.value is _UNBOUND):
                continue
            if symbol.value is _UNBOUND:
                _reject(prefix + name, symbol.value, node, 'unresolved name')
            inputs[name] = _binding_key(symbol.value, prefix + name, node, projection)
        if hasattr(node, '_pc_bound_value'):
            literals.append(_binding_key(
                node._pc_bound_value.value, prefix + 'bound value', node, projection))

    # Source-backed bodies are invalidated by the build cache. Generated
    # functions at one location may have several bodies in the same session.
    body = origin if origin is not None else ast.dump(prepared)
    signature = _binding_key((params, result), prefix + 'signature', syntax, projection)
    if defaults:
        signature = (signature, _binding_key(defaults, prefix + 'defaults', syntax, projection))
    options = (tuple(sorted(attrs or ())), linkage, visibility,
               native_abi.identity if native_abi else None)
    return _Definition(syntax.name, body, signature, tuple(sorted(inputs.items())),
                       tuple(literals), options, projection.graph())


def factory_inputs(args, kwargs, node):
    """Memoize Python factory calls separately from the generated definition."""
    projection = _Projection()
    key = _binding_key((args, kwargs), 'factory arguments', node, projection)
    return key, projection.graph()


def automatic_suffix(source_file, definitions):
    identity = ('auto-v2', source_file, definitions)
    return AutomaticSuffix('auto_' + _digest(identity)[:32], identity)


def automatic_effect_suffix(previous, overrides, manager, node):
    """Use prior labels for inherited overrides, including explicit opaque ones."""
    inherited = tuple(sorted(
        (name, str(label)) for name, label in previous.override_suffixes.items()
        if name not in overrides))
    projection = _Projection()
    providers = tuple(
        (name, _binding_key(overrides[name], name, node, projection))
        for name in sorted(overrides) if not manager.is_direct_assignment(name))
    identity = ('effect-v2', inherited, providers, projection.graph())
    return AutomaticEffectSuffix('effect_' + _digest(identity)[:32], identity)
