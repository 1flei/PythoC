# -*- coding: utf-8 -*-
"""
@compile decorator: Compile Python functions to native code.

Key design decisions (from dependency_cache.md):
- Group Key: 4-tuple (source_file, scope, compile_suffix, effect_suffix)
- compile_suffix: from @compile(suffix=T), NOT contagious
- effect_suffix: from with effect(suffix=X), IS contagious to transitive calls
- Mangled names: name_{compile_suffix}_{effect_suffix}
- Same effect_suffix = same implementation = reused across all callers
"""
import inspect
import os
import ast
import sys
from types import MappingProxyType
from typing import Optional


# Sentinel value to distinguish "not provided" from "provided as None"
_SCOPE_NOT_PROVIDED = object()

from ..compiler import LLVMCompiler
from ..registry import register_struct_from_class, get_unified_registry
from ..context import (
    FunctionBindingState, INHERIT_EFFECT_SUFFIX, capture_compile_context,
    resolve_effect_suffix,
)

from .structs import (
    compile_dynamic_class as _compile_dynamic_class,
)
from .visible import AccessibleSymbols
from .mangling import mangle_function_name as _mangle_function_name

# Import new utility modules
from ..utils.frame_utils import find_caller_frame
from ..utils.path_utils import build_directory, sanitize_filename, get_build_paths
from ..utils.naming import normalize_suffix, registration_inputs
from ..utils.inspect_utils import (
    get_function_file_and_source, get_function_start_line,
)
from ..build.output_manager import (
    get_output_manager,
    flush_all_pending_outputs,
)
from ..logger import logger
from ..source import SourceLocation, set_ast_source


DEFAULT_EFFECT_KEY = "__default__"


def _extract_raw_annotations(func_ast):
    """Extract raw annotation AST nodes from a function definition.

    Returns a dict mapping parameter names to their annotation AST nodes and
    the key ``'return'`` to the return annotation node.
    """
    raw = {}
    if func_ast.returns is not None:
        raw['return'] = func_ast.returns
    for arg in func_ast.args.args:
        if arg.annotation is not None:
            raw[arg.arg] = arg.annotation
    return raw


def _materialize_single_specialization(template_wrapper, effect_key, effect_bindings):
    """Materialize one wrapper specialization and queue its compilation."""
    state = getattr(template_wrapper, '_binding', template_wrapper._state)
    func_info = getattr(template_wrapper, '_func_info', None)
    with state.lock:
        if effect_key in state.effect_specialized_cache:
            return state.effect_specialized_cache[effect_key]

        if effect_key == DEFAULT_EFFECT_KEY:
            # Default: queue the template's own compile_callback in-place
            om = _output_manager_for_state(state)
            om.queue_compilation(
                state.group_key,
                state.template_compile_callback,
                func_info,
            )
            state.is_template = False
            state.effect_specialized_cache[DEFAULT_EFFECT_KEY] = template_wrapper
            logger.debug(f"Materialized default specialization: {state.original_name}")
            return template_wrapper
        # Non-default: call _compile_impl with effect_suffix
        from ..effect import restore_effect_context

        logger.debug(f"Materializing specialization: {state.original_name}_{effect_key}")

        with state.session, restore_effect_context(effect_bindings):
            specialized_wrapper = state.specialize(effect_key)

        state.effect_specialized_cache[effect_key] = specialized_wrapper
        return specialized_wrapper


def _iter_global_compiled_wrappers(group_wrappers):
    """Yield compiled wrappers referenced by group wrapper global namespaces."""
    seen = set()
    for wrapper in group_wrappers:
        binding = getattr(wrapper, '_binding', getattr(wrapper, '_state', None))
        globals_dict = getattr(binding, 'compilation_globals', None) if binding else None
        if not isinstance(globals_dict, dict):
            continue
        for value in globals_dict.values():
            candidates = [value]
            value_dict = getattr(value, '__dict__', None)
            if isinstance(value_dict, (dict, MappingProxyType)):
                candidates.extend(value_dict.values())
            for candidate in candidates:
                if not callable(candidate) or not getattr(candidate, '_is_compiled', False):
                    continue
                if id(candidate) in seen:
                    continue
                seen.add(id(candidate))
                yield candidate


def _effect_specialized_equivalent(value, effect_key):
    """Return value's already-materialized specialization for effect_key."""
    if not callable(value) or not getattr(value, '_is_compiled', False):
        return None
    binding = getattr(value, '_binding', getattr(value, '_state', None))
    if binding is None:
        return None
    if binding.effect_suffix == effect_key:
        return value
    if binding.effect_suffix is not None:
        return None
    return binding.effect_specialized_cache.get(effect_key)


def _copy_with_effect_specialized_attrs(value, resolve):
    """Return a shallow namespace/copy with compiled attrs specialized."""
    from types import ModuleType
    if isinstance(value, ModuleType):
        return None

    value_dict = getattr(value, '__dict__', None)
    if value_dict is None or not hasattr(value_dict, 'items'):
        return None

    replacements = {}
    for attr_name in value_dict:
        if attr_name.startswith('__'):
            continue
        try:
            attr_value = getattr(value, attr_name)
        except Exception:
            continue
        replacement = resolve(attr_value)
        if replacement is not None and replacement is not attr_value:
            replacements[attr_name] = replacement

    if not replacements:
        return None

    from types import SimpleNamespace

    if isinstance(value, type):
        attrs = {}
        for attr_name in value_dict:
            if attr_name.startswith('__'):
                continue
            try:
                attrs[attr_name] = getattr(value, attr_name)
            except Exception:
                pass
        attrs.update(replacements)
        return SimpleNamespace(**attrs)

    import copy
    try:
        cloned = copy.copy(value)
        for attr_name, replacement in replacements.items():
            setattr(cloned, attr_name, replacement)
        return cloned
    except Exception:
        attrs = {}
        for attr_name in value_dict:
            if attr_name.startswith('__'):
                continue
            try:
                attrs[attr_name] = getattr(value, attr_name)
            except Exception:
                pass
        attrs.update(replacements)
        return SimpleNamespace(**attrs)


def _bind_effect_globals(syntax, globals_dict, resolve, replacement_cache):
    """Bind imported functions and methods to their definition environment."""
    from .._inline.definition_bindings import DefinitionSymbol

    methods = {}
    for name, value in globals_dict.items():
        # A semantic type must retain its identity. Keep its method bindings
        # on the access syntax so they travel with an inlined producer.
        if isinstance(value, type) and (
            hasattr(value, 'get_llvm_type')
            or hasattr(value, '_field_types')
            or hasattr(value, '_enum_info')
        ):
            for attr, member in vars(value).items():
                replacement = resolve(member)
                if replacement is not None and replacement is not member:
                    methods.setdefault(attr, {})[member] = replacement
            continue

        key = id(value)
        if key not in replacement_cache:
            replacement = resolve(value)
            if replacement is None:
                replacement = _copy_with_effect_specialized_attrs(value, resolve)
            replacement_cache[key] = replacement
        replacement = replacement_cache[key]
        if replacement is not None and replacement is not value:
            globals_dict[name] = replacement

    if methods:
        for node in ast.walk(syntax):
            if isinstance(node, ast.Attribute) and node.attr in methods:
                node._definition_methods = DefinitionSymbol(node.attr, methods[node.attr])


def _rewrite_globals_to_effect_specializations(wrappers, effect_key, by_name=None):
    """Bind ordinary globals while keeping captured effect providers fixed."""
    replacement_cache = {}

    def resolve(value):
        return _effect_specialized_equivalent(value, effect_key)

    for wrapper in wrappers:
        binding = getattr(wrapper, '_binding', getattr(wrapper, '_state', None))
        globals_dict = getattr(binding, 'compilation_globals', None) if binding else None
        if not isinstance(globals_dict, dict):
            continue

        if by_name:
            globals_dict.update(
                (name, by_name[name]) for name in binding.referenced_names
                if name in by_name)

        _bind_effect_globals(wrapper._func_info.ast_node, globals_dict, resolve,
                             replacement_cache)


def materialize_group_specialization(template_wrapper, effect_key, effect_bindings, _visited=None):
    """Materialize a whole compilation group for one effect suffix.

    Effect specialization is group-level for build planning: once any symbol in
    a group is required under an effect suffix, all wrappers from the
    corresponding base group are materialized before object build starts.
    Provider bindings retain their original references; they do not exempt a
    declaration from ordinary specialization. Imported compiled wrappers from
    the group's global namespace are conservatively expanded too; this uses
    groups/imports and does not require call-site visitation.
    """
    if effect_key == DEFAULT_EFFECT_KEY:
        return _materialize_single_specialization(
            template_wrapper, effect_key, effect_bindings,
        )

    state = getattr(template_wrapper, '_binding', template_wrapper._state)
    group_key = state.group_key
    if not group_key or len(group_key) != 4:
        return _materialize_single_specialization(
            template_wrapper, effect_key, effect_bindings,
        )

    base_group_key = (group_key[0], group_key[1], group_key[2], None)
    if _visited is None:
        _visited = set()
    if base_group_key in _visited:
        return state.effect_specialized_cache.get(effect_key) or template_wrapper
    _visited.add(base_group_key)

    om = _output_manager_for_state(state)
    group_wrappers = om.get_group_wrappers(base_group_key)
    if not group_wrappers:
        return _materialize_single_specialization(
            template_wrapper, effect_key, effect_bindings,
        )

    eligible_wrappers = []
    for wrapper in group_wrappers:
        binding = getattr(wrapper, '_binding', getattr(wrapper, '_state', None))
        if binding is None or binding.effect_suffix is not None:
            continue
        eligible_wrappers.append(wrapper)

    wrapper_ids = tuple(id(wrapper) for wrapper in eligible_wrappers)
    if om.get_group_effect_specialization(base_group_key, effect_key, wrapper_ids):
        return state.effect_specialized_cache.get(effect_key) or template_wrapper

    selected = None
    specialized_by_name = {}
    specialized_wrappers = []
    for wrapper in eligible_wrappers:
        binding = getattr(wrapper, '_binding', getattr(wrapper, '_state', None))
        specialized = _materialize_single_specialization(
            wrapper, effect_key, effect_bindings,
        )
        spec_binding = getattr(specialized, '_binding', getattr(specialized, '_state', None))
        if spec_binding is not None:
            spec_binding.is_group_specialization = True
            specialized_wrappers.append(specialized)
            specialized_by_name[binding.original_name] = specialized
        if wrapper is template_wrapper:
            selected = specialized

    # Keep same-group lexical calls inside the specialized group.  Without this,
    # a specialized function whose body calls another function from the same
    # source file would still see the default wrapper in its captured globals.
    _rewrite_globals_to_effect_specializations(
        specialized_wrappers, effect_key, specialized_by_name,
    )

    for imported_wrapper in _iter_global_compiled_wrappers(group_wrappers):
        binding = getattr(imported_wrapper, '_binding', getattr(imported_wrapper, '_state', None))
        if binding is None:
            continue
        if binding.effect_suffix is not None:
            if binding.effect_suffix != effect_key or not binding.group_key or len(binding.group_key) != 4:
                continue
            imported_base_key = (
                binding.group_key[0], binding.group_key[1], binding.group_key[2], None
            )
            imported_base_wrappers = om.get_group_wrappers(imported_base_key)
            if not imported_base_wrappers:
                continue
            imported_wrapper = imported_base_wrappers[0]
        materialize_group_specialization(
            imported_wrapper, effect_key, effect_bindings, _visited,
        )

    # Imported wrappers and factory-captured wrappers have now been materialized
    # recursively.  Rewrite closure/global references such as linearize's
    # ``acquire_func`` and cross-module imports (e.g. c_parser -> c_ast) to the
    # matching effect-specialized bindings before object compilation starts.
    _rewrite_globals_to_effect_specializations(
        specialized_wrappers, effect_key, specialized_by_name,
    )

    om.record_group_effect_specialization(
        base_group_key, effect_key, wrapper_ids, specialized_by_name,
    )

    return selected or state.effect_specialized_cache.get(effect_key) or template_wrapper


def materialize_specialization(template_wrapper, effect_key, effect_bindings):
    """Materialize a specialization from a wrapper.

    Non-default effect specialization is intentionally group-level so object
    build sees a frozen symbol set instead of discovering extra functions during
    codegen.
    """
    if effect_key == DEFAULT_EFFECT_KEY:
        return _materialize_single_specialization(
            template_wrapper, effect_key, effect_bindings,
        )
    return materialize_group_specialization(
        template_wrapper, effect_key, effect_bindings,
    )


def _get_registry():
    """Registry of the currently active compile session."""
    return get_unified_registry()


def _output_manager_for_state(state):
    """Resolve the OutputManager through the binding's compile session."""
    session = getattr(state, 'session', None)
    if session is None:
        raise RuntimeError(
            "FunctionBindingState has no compile session: bindings must be "
            "created through @compile inside an active session "
            "(pythoc.init() or 'with CompileSession():')"
        )
    om = session.output_manager
    if om is None:
        # Lazily create on the binding's own session, not the caller's.
        token = session.activate()
        try:
            om = get_output_manager()
        finally:
            session.deactivate(token)
    return om


def get_compiler(source_file, user_globals, has_suffix=False):
    """Get or create compiler instance for source file.
    
    Args:
        source_file: Source file path
        user_globals: User globals for compilation
        has_suffix: If True, always create new compiler (suffix group)
    """
    registry = _get_registry()
    if has_suffix:
        # Suffix group: new compiler instance
        compiler = LLVMCompiler(user_globals=user_globals)
    else:
        # No suffix: reuse existing compiler for source file if available
        existing_compiler = registry.get_compiler(source_file)
        if existing_compiler:
            compiler = existing_compiler
            compiler.update_globals(user_globals)
        else:
            compiler = LLVMCompiler(user_globals=user_globals)
            registry.register_compiler(source_file, compiler)
    return compiler


def compile(func_or_class=None, suffix=None, attrs=None,
            linkage=None, _effect_suffix=None, _effect_scope=_SCOPE_NOT_PROVIDED,
            *, visibility=None, native_abi=None, diagnose_at_call=False,
            autosuffix=False):
    """
    Compile a Python function or class to native code.
    
    Args:
        func_or_class: Function or class to compile
        suffix: Explicit compile_suffix for function naming (from @compile(suffix=T))
                Each function chooses its own suffix. Include any external Python
                configuration that selects different generated behavior, including
                the choice of modules imported during lowering. Reusing
                the same specialization for different such behavior is undefined.
                An effect namespace contributes the import suffix that bound it,
                or None for its default.
        autosuffix: Derive a stable suffix from the function signature,
                evaluated defaults and referenced bindings. Custom objects
                can define __pc_autosuffix__
                or use pythoc.autosuffix.register to describe their compile-time
                state. Captured compiled classes include their module, qualified
                name and native type. If one class factory selects different
                operations, distinguish them with a class suffix or a
                __pc_autosuffix__ classmethod returning those bindings.
                Unsupported inputs require an explicit suffix instead.
                Captures must stay unchanged through lowering.
        attrs: Set of LLVM function-level attributes (e.g. {'readnone', 'nounwind'}).
               Applied to cross-module `declare` so the optimizer can treat calls
               as pure/no-side-effect, enabling CSE and store forwarding.
        linkage: Linkage kind for the emitted function definition, or for
               class-level static members when decorating a class:
               'external' (default for functions), 'internal' (like a C
               static; module-private), 'weak_odr' or 'linkonce_odr' (like
               C++ inline/ODR definitions, allowing multiple modules to
               define the same symbol; default for class statics).
        visibility: Export visibility of a function definition on supporting
               targets. Accepts 'default', 'hidden', or 'protected'.
        native_abi: Use an explicit NativeABI with the annotated carrier types.
        diagnose_at_call: Report yield expansion errors at the caller instead of the definition.
        _effect_suffix: Internal parameter for effect override (from with effect(suffix=X)).
                This IS contagious - propagates to transitive calls that use effects.
        _effect_scope: Internal parameter for transitive effect compilation.
                When generating effect-specialized versions from within pythoc internals,
                this preserves the original function's scope. Use _SCOPE_NOT_PROVIDED
                sentinel to distinguish "not provided" from "provided as None" (module-level).
                
    Group Key Design (4-tuple):
        (source_file, scope, compile_suffix, effect_suffix)
        
        - source_file: Always the file where the function is defined (NOT caller's file)
        - scope: The enclosing factory function name with .<locals> suffix
        - compile_suffix: From @compile(suffix=T), for generic instantiation
        - effect_suffix: From with effect(suffix=X), for effect override versions
        
    Symbol Naming:
        - name_{compile_suffix}_{effect_suffix} (compile_suffix first, then effect_suffix)
        - e.g., add_i32_mock for @compile(suffix=i32) with effect(suffix="mock")
    """
    from .visible import capture_caller_symbols, definition_names
    captured_symbols = (capture_caller_symbols(
        depth=1, names=definition_names(func_or_class))
        if func_or_class is not None else None)
    
    fn_attrs = set(attrs) if attrs else set()
    option_node = logger.current_location() or SourceLocation.from_frame(sys._getframe(1))
    if autosuffix:
        from ..autosuffix import check_options
        check_options(suffix, option_node)
    compile_suffix = normalize_suffix(suffix)
    if native_abi is not None:
        from ..artifact.native_abi import _validate_native_abi

        _validate_native_abi(native_abi, option_node)

    from ..ir_helpers import validate_func_linkage, validate_symbol_visibility
    func_name = getattr(func_or_class, '__name__', None)
    # Class statics default to weak_odr (one program-wide entity, like a C++
    # inline static member); 'internal' gives module-private storage instead.
    # Keep the requested value before validate_func_linkage collapses
    # 'external' to None for functions.
    static_linkage = linkage if linkage else 'weak_odr'
    if linkage is not None or visibility is not None:
        linkage = validate_func_linkage(linkage, option_node, func_name)
        visibility = validate_symbol_visibility(visibility, option_node)
    
    # Get effect_suffix from context if not explicitly provided
    effect_suffix = resolve_effect_suffix(
        INHERIT_EFFECT_SUFFIX if _effect_suffix is None else _effect_suffix)
    
    if func_or_class is None:
        def decorator(f):
            return _compile_impl(f, option_node,
                                compile_suffix=compile_suffix, autosuffix=autosuffix,
                                effect_suffix=effect_suffix,
                                captured_symbols=capture_caller_symbols(
                                    depth=1, names=definition_names(f)),
                                effect_scope=_effect_scope,
                                fn_attrs=fn_attrs,
                                linkage=linkage,
                                visibility=visibility,
                                native_abi=native_abi,
                                static_linkage=static_linkage,
                                diagnose_at_call=diagnose_at_call)
        return decorator

    return _compile_impl(func_or_class, option_node,
                        compile_suffix=compile_suffix, autosuffix=autosuffix,
                        effect_suffix=effect_suffix,
                        captured_symbols=captured_symbols,
                        effect_scope=_effect_scope,
                        fn_attrs=fn_attrs,
                        linkage=linkage,
                        visibility=visibility,
                        native_abi=native_abi,
                        static_linkage=static_linkage,
                        diagnose_at_call=diagnose_at_call)


def _compile_impl(func_or_class, option_node,
                  compile_suffix: Optional[str] = None, 
                  effect_suffix: Optional[str] = None,
                  captured_symbols=None,
                  effect_scope=_SCOPE_NOT_PROVIDED,
                  fn_attrs=None,
                  linkage=None,
                  visibility=None,
                  native_abi=None,
                  static_linkage='weak_odr',
                  diagnose_at_call=False, autosuffix=False):
    """Internal implementation of compile decorator.
    
    Uses 4-tuple group_key: (source_file, scope, compile_suffix, effect_suffix)
    
    Args:
        func_or_class: Function or class to compile
        compile_suffix: From @compile(suffix=T), NOT contagious
        effect_suffix: From effect context, IS contagious to transitive calls
        captured_symbols: Symbols captured at decoration time
        effect_scope: Override scope for transitive effect compilation.
                     _SCOPE_NOT_PROVIDED means use get_definition_scope().
                     None means module-level scope.
        fn_attrs: Set of LLVM function-level attributes for cross-module declares.
        linkage: Normalized linkage kind (None = default external); already
                 validated by the public compile() entry point.
        static_linkage: Linkage for class-level static members. Defaults to
                 weak_odr (one program-wide entity, like a C++ inline static
                 member); 'internal' gives module-private storage instead.
                 '@compile(linkage=...)' on a class forwards that kind to
                 every static member.
    """
    from ..session import CompileSession
    session = CompileSession.current()
    if inspect.isclass(func_or_class):
        if autosuffix:
            logger.error('autosuffix requires a standalone function. Use an explicit suffix=... for classes',
                         node=option_node, exc_type=TypeError)
        if diagnose_at_call:
            logger.error('diagnose_at_call requires a function with yield',
                         node=option_node, exc_type=TypeError)
        if native_abi is not None:
            logger.error('native_abi applies only to functions',
                         node=option_node, exc_type=TypeError)
        if visibility is not None:
            logger.error('function visibility applies only to functions',
                         node=option_node, exc_type=TypeError)
        cls = _compile_dynamic_class(
            func_or_class,
            suffix=compile_suffix,
            captured_symbols=captured_symbols,
            static_linkage=static_linkage,
            effect_suffix=effect_suffix,
        )
        from .class_statics import _StaticMember, _register_static_definition
        for member, _, pc_type, initializer in cls._type_declaration:
            if (member in cls._static_members and isinstance(initializer, _StaticMember)
                    and not session.is_source_only(cls, member)):
                _register_static_definition(cls, member, pc_type, initializer, option_node)
        return cls

    func = func_or_class

    from ..python_call import create_compiled_callable, try_bind_installed_adapter
    if session.is_source_only(func):
        return func
    definition_context = capture_compile_context(effect_suffix)

    wrapper = create_compiled_callable(func)
    wrapper.__wrapped__ = func

    source_file, source_code = get_function_file_and_source(func)
    # meta.compile_ast groups definitions by their physical source path.
    # A module imported through a symlink must share that group.
    source_file = os.path.realpath(source_file)
    
    # Get function start line for accurate error messages
    start_line = get_function_start_line(func)
    diagnostic_source = (source_file, start_line - 1)

    func_source = source_code
    try:
        func_ast = ast.parse(func_source).body[0]
    except SyntaxError as error:
        node = SourceLocation(source_file, start_line - 1 + error.lineno, error.offset - 1)
        logger.error(f'Failed to parse function {func.__name__}: {error.msg}',
                     node=node, exc_type=SyntaxError)
    except IndexError:
        logger.error(f'No source found for function {func.__name__}',
                     node=SourceLocation(source_file, start_line), exc_type=ValueError)
    if not isinstance(func_ast, ast.FunctionDef):
        with logger.at_node(func_ast, source=diagnostic_source):
            logger.error(f"Expected FunctionDef, got {type(func_ast).__name__}", node=func_ast)

    from ..ast_visitor.yield_transform import analyze_yield_function
    from ..call_normalization import native_positional_parameters

    yield_analyzer = analyze_yield_function(func_ast)
    if autosuffix and yield_analyzer:
        logger.error('autosuffix requires a standalone function. Use an explicit suffix=... for yield',
                     node=option_node, exc_type=TypeError)
    if diagnose_at_call and not yield_analyzer:
        logger.error('diagnose_at_call requires a function with yield',
                     node=option_node, exc_type=TypeError)
    if yield_analyzer and visibility is not None:
        logger.error('Native visibility requires a standalone function',
                     node=option_node, exc_type=TypeError)
    if yield_analyzer and native_abi is not None:
        logger.error('native_abi requires a standalone function',
                     node=option_node, exc_type=TypeError)

    registry = _get_registry()
    from .visible import definition_names, get_all_accessible_symbols
    names = definition_names(func, func_ast)
    captured_symbols = {name: captured_symbols[name] for name in names
                        if name in (captured_symbols or {})}
    user_globals = get_all_accessible_symbols(
        func, 
        include_closure=True, 
        include_builtins=True,
        captured_symbols=captured_symbols,
        names=names,
    )

    # Determine if we have any suffix (for compiler instance decision)
    has_suffix = autosuffix or compile_suffix is not None or effect_suffix is not None
    compiler = get_compiler(source_file=source_file, user_globals=user_globals, has_suffix=has_suffix)

    registry.register_function_source(source_file, func.__name__, func_source)

    actual_func_name = func.__name__

    if yield_analyzer:
        func_ast._pc_diagnose_expansion_at_call = diagnose_at_call
        set_ast_source(func_ast, diagnostic_source)
        from ..ast_visitor.yield_transform import create_yield_iterator_wrapper
        return create_yield_iterator_wrapper(
            func, func_ast, user_globals, compile_suffix=compile_suffix)

    with logger.at_node(func_ast, source=diagnostic_source):
        param_names = [arg.arg for arg in native_positional_parameters(func_ast)]

        from ..registry import FunctionInfo
        from ..type_resolver import TypeResolver

        type_resolver = TypeResolver(compiler.module.context, user_globals=user_globals)
        return_type_hint = None
        param_type_hints = {}

        if hasattr(func, '__annotations__') and func.__annotations__:
            from ..builtin_entities import BuiltinEntity
            from .annotation_resolver import resolve_annotations_dict

            resolved_annotations = resolve_annotations_dict(
                func.__annotations__, type_resolver, _extract_raw_annotations(func_ast)
            )
        
            for param_name, resolved_type in resolved_annotations.items():
                if param_name == 'return':
                    if isinstance(resolved_type, type) and issubclass(resolved_type, BuiltinEntity):
                        if resolved_type.can_be_type():
                            return_type_hint = resolved_type
                    elif isinstance(resolved_type, str):
                        pass
                    else:
                        return_type_hint = resolved_type
                else:
                    if isinstance(resolved_type, type) and issubclass(resolved_type, BuiltinEntity):
                        if resolved_type.can_be_type():
                            param_type_hints[param_name] = resolved_type
                    elif not isinstance(resolved_type, str):
                        param_type_hints[param_name] = resolved_type
            if return_type_hint is None:
                from ..builtin_entities.types import void
                return_type_hint = void
        else:
            if func_ast.returns:
                return_type_hint = type_resolver.resolve_annotation(func_ast.returns, func_ast.returns)
            else:
                from ..builtin_entities.types import void
                return_type_hint = void
            for arg in func_ast.args.args:
                if arg.annotation:
                    param_type = type_resolver.resolve_annotation(arg.annotation, arg.annotation)
                    if param_type:
                        param_type_hints[arg.arg] = param_type
        from ..ast_visitor.varargs import resolve_varargs, resolve_kwargs
        resolved_varargs = resolve_varargs(func_ast, type_resolver)
        varargs_name = resolved_varargs.param_name
        if resolved_varargs.is_typed and varargs_name in param_type_hints:
            del param_type_hints[varargs_name]

        if resolved_varargs.is_typed:
            # *args: T -> single parameter of type T (symmetric with **kwargs: T)
            param_names.append(varargs_name)
            param_type_hints[varargs_name] = resolved_varargs.parsed_type

        # **kwargs: T -> add a single parameter of type T
        resolved_kwargs = resolve_kwargs(func_ast, type_resolver)
        if resolved_kwargs.is_typed:
            param_names.append(resolved_kwargs.param_name)
            param_type_hints[resolved_kwargs.param_name] = resolved_kwargs.parsed_type

    if autosuffix:
        from ..autosuffix import automatic_suffix, definition_key

        origin = None if hasattr(func, '__pc_source__') else (func.__qualname__, start_line)
        # Python adapters embed evaluated defaults, including factory values
        # that never appear in the native function body.
        defaults = {name: param.default
                    for name, param in inspect.signature(func).parameters.items()
                    if param.default is not inspect.Parameter.empty}
        with logger.at_node(func_ast, source=diagnostic_source):
            key = definition_key(
                func_ast, user_globals, param_type_hints, return_type_hint, fn_attrs,
                defaults=defaults, origin=origin, linkage=linkage,
                visibility=visibility, native_abi=native_abi)
        compile_suffix = automatic_suffix(source_file, (key,))

    # Build mangled name: name_{compile_suffix}_{effect_suffix}
    # compile_suffix comes first, then effect_suffix
    suffix_parts = [part for part in (compile_suffix, effect_suffix) if part]
    if suffix_parts:
        actual_func_name = '_'.join([actual_func_name, *suffix_parts])

    mangled_name = actual_func_name if actual_func_name != func.__name__ else None
    if mangled_name is not None:
        import copy
        func_ast = copy.deepcopy(func_ast)
        func_ast.name = mangled_name

    # Determine grouping key and output paths
    # Design: group_key = (source_file, scope, compile_suffix, effect_suffix)
    output_manager = session.output_manager
    if output_manager is None:
        output_manager = get_output_manager()
    
    if effect_scope is not _SCOPE_NOT_PROVIDED:
        scope_name = effect_scope
    elif compile_suffix or effect_suffix:
        # Identical specializations need the same object owner from any caller.
        scope_name = func.__qualname__.rpartition('.')[0] or None
    else:
        scope_name = None
    
    # Sanitize components for filename
    safe_scope_name = sanitize_filename(scope_name) if scope_name else None
    safe_compile_suffix = sanitize_filename(compile_suffix) if compile_suffix else None
    safe_effect_suffix = sanitize_filename(effect_suffix) if effect_suffix else None
    
    # Build 4-tuple group key
    group_key = (source_file, safe_scope_name, safe_compile_suffix, safe_effect_suffix)
    
    # Build output file paths
    if compile_suffix or effect_suffix:
        build_dir = build_directory(source_file)
        base_name = os.path.splitext(os.path.basename(source_file))[0]
        
        # Build filename: base.scope.compile_suffix.effect_suffix.{ll,o,so}
        file_parts = [base_name]
        if safe_scope_name:
            file_parts.append(safe_scope_name)
        if safe_compile_suffix:
            file_parts.append(safe_compile_suffix)
        if safe_effect_suffix:
            file_parts.append(safe_effect_suffix)
        file_base = '.'.join(file_parts)
        
        os.makedirs(build_dir, exist_ok=True)
        ir_file = os.path.join(build_dir, f"{file_base}.ll")
        obj_file = os.path.join(build_dir, f"{file_base}.o")
        from ..utils.link_utils import get_shared_lib_extension
        so_file = os.path.join(build_dir, f"{file_base}{get_shared_lib_extension()}")
    else:
        # No suffix: use standard paths
        build_dir, ir_file, obj_file, so_file = get_build_paths(source_file)

    from ..build.artifact_identity import verify_artifact_identity
    verify_artifact_identity(
        obj_file, so_file, scope=scope_name, suffix=compile_suffix,
        effect_suffix=effect_suffix)
    
    # Note: We do NOT check cache here. Cache is checked at flush time.
    # This allows all @compile decorators to register before any flush happens.

    func_info = FunctionInfo(
        name=func.__name__,
        source_file=source_file,
        ast_node=func_ast,
        source_start_line=start_line,
        source_code=func_source,
        return_type_hint=return_type_hint,
        param_type_hints=param_type_hints,
        param_names=param_names,
        overload_enabled=False,
        fn_attrs=fn_attrs or set(),
        linkage=linkage,
        visibility=visibility,
        native_abi=native_abi,
        has_llvm_varargs=resolved_varargs.has_llvm_varargs,
        has_varargs=resolved_varargs.is_typed,
        has_kwargs=resolved_kwargs.is_typed,
    )

    from ..build.cache import fingerprint_function_content, function_registration_identity
    inputs = registration_inputs(compile_suffix, func_info.name, user_globals)
    content = fingerprint_function_content(
        func_ast, inputs, include_ast=hasattr(func, '__pc_source__'))
    registration_identity = function_registration_identity(
        func_info, func_ast, inputs, content, output_manager.registration_labels)

    # Repeated declarations share one registration in the current session.
    with logger.at_node(func_ast, source=diagnostic_source):
        existing_wrapper = _try_reuse_cached_wrapper(
            output_manager, group_key, func, wrapper,
            compile_suffix, effect_suffix, registration_identity,
            native_symbol=actual_func_name, node=func_ast,
        )
    if existing_wrapper is not None:
        try_bind_installed_adapter(existing_wrapper)
        return existing_wrapper

    group_compiler = compiler
    
    group = output_manager.get_or_create_group(
        group_key, group_compiler, ir_file, obj_file, so_file, 
        source_file
    )
    compiler = group['compiler']
    # File-backed functions (source parsed from source_file) need no AST
    # component in the fingerprint: the file's mtime already keys its
    # content.  The fingerprint then only covers captured environment
    # values.  Functions with pre-stored source (__pc_source__, e.g.
    # yield-generated wrappers) may not match the file's current text, so
    # they keep the full AST digest.
    if content.digest:
        group.setdefault('_ast_content_hashes', []).append(content.digest)
        if content.captured:
            output_manager.record_nested_captured_hash(content.digest)
    logger.debug(f"@compile {func.__name__}: group_key={group_key}")
    
    binding_state = FunctionBindingState(
        compiler=compiler,
        so_file=so_file,
        source_file=source_file,
        mangled_name=mangled_name,
        original_name=func.__name__,
        actual_func_name=actual_func_name,
        group_key=group_key,
        compile_suffix=compile_suffix,
        registration_identity=registration_identity,
        captured_symbols=captured_symbols,
        referenced_names=frozenset(names),
        compilation_globals=AccessibleSymbols(
            user_globals,
            live_globals=getattr(user_globals, 'live_globals', None),
        ),
        wrapper=wrapper,
        **definition_context,
    )
    func_info.binding_state = binding_state
    wrapper._func_info = func_info
    wrapper._signature = func_info
    wrapper._binding = binding_state
    wrapper._state = binding_state  # Compatibility alias; `_binding` is canonical.

    compile_callback = _make_compile_callback(wrapper, func_info)

    def specialize(effect_key):
        st = wrapper._binding
        return _compile_impl(
            func, option_node, compile_suffix=st.compile_suffix, effect_suffix=effect_key,
            captured_symbols=st.captured_symbols, effect_scope=scope_name,
            fn_attrs=func_info.fn_attrs,
            linkage=func_info.linkage, visibility=func_info.visibility,
            native_abi=func_info.native_abi)

    binding_state.specialize = specialize
    
    from ..effect import is_effect_suffix_suppressed, effect as _effect_singleton
    # Template condition: suppress_effect_suffix() is hiding a real suffix AND
    # this wrapper has no compile_suffix AND no effect_suffix.
    # This means: module-level @compile running inside the import hook's suppress context.
    # Linearize is safe: it always sets compile_suffix via @compile(suffix=X).
    _has_suppressed_suffix = (is_effect_suffix_suppressed()
                              and _effect_singleton._get_current_suffix() is not None)
    _should_be_template = (_has_suppressed_suffix
                           and effect_suffix is None
                           and compile_suffix is None)

    if _should_be_template:
        binding_state.is_template = True
        binding_state.template_compile_callback = compile_callback
        logger.debug(f"@compile {func.__name__}: created as template (suppress active)")
    else:
        output_manager.queue_compilation(group_key, compile_callback, func_info)
        binding_state.is_template = False

    # Backward-compat aliases for external consumers (tests, etc.)
    wrapper._so_file = wrapper._binding.so_file
    wrapper._source_file = wrapper._binding.source_file
    wrapper._compiler = wrapper._binding.compiler
    wrapper._original_name = wrapper._binding.original_name
    wrapper._actual_func_name = wrapper._binding.actual_func_name
    wrapper._mangled_name = wrapper._binding.mangled_name
    wrapper._group_key = wrapper._binding.group_key
    wrapper._compile_suffix = wrapper._binding.compile_suffix
    wrapper._effect_suffix = wrapper._binding.effect_suffix

    output_manager.add_wrapper_to_group(group_key, wrapper)
    
    def get_effect_specialized(target_effect_suffix, effect_overrides):
        """Get or create an effect-specialized version of this wrapper."""
        if wrapper._binding.effect_suffix == target_effect_suffix:
            return wrapper

        return materialize_specialization(wrapper, target_effect_suffix, effect_overrides)

    wrapper.get_effect_specialized = get_effect_specialized

    def handle_call(visitor, func_ref, args, node):
        """Handle calling a @compile function."""
        from ..call_normalization import lower_compile_handle_call
        return lower_compile_handle_call(wrapper, visitor, func_ref, args, node)

    wrapper.handle_call = handle_call
    wrapper._is_compiled = True
    try_bind_installed_adapter(wrapper)
    return wrapper


def _make_compile_callback(wrapper, func_info):
    """Run source and generated definitions through one lowering lifecycle."""
    from ..effect import restore_effect_context, push_compilation_context, pop_compilation_context

    def compile_callback(compiler):
        binding = wrapper._binding
        if binding.effect_suffix:
            push_compilation_context(binding)
        try:
            with restore_effect_context(binding.captured_effect_context):
                compiler.compile_function_from_ast(
                    func_info.ast_node, func_info.source_code, reset_module=False,
                    param_type_hints=func_info.param_type_hints,
                    return_type_hint=func_info.return_type_hint,
                    user_globals=binding.compilation_globals,
                    group_key=binding.group_key, func_state=binding,
                    source_start_line=func_info.source_start_line,
                    original_name=binding.original_name)
        finally:
            if binding.effect_suffix:
                pop_compilation_context()
        if binding.active_frame is not None:
            wrapper._func_info.effect_dependencies = binding.active_frame.effect_usage

    return compile_callback


def _clone_binding_to_wrapper(binding, existing, wrapper):
    """Clone binding state from *existing* wrapper onto *new* wrapper."""
    import copy
    new_binding = copy.copy(binding)
    new_binding.wrapper = wrapper

    wrapper._binding = new_binding
    wrapper._state = new_binding
    wrapper._func_info = existing._func_info
    wrapper._signature = existing._signature

    # Backward-compat aliases
    wrapper._so_file = new_binding.so_file
    wrapper._source_file = new_binding.source_file
    wrapper._compiler = new_binding.compiler
    wrapper._original_name = new_binding.original_name
    wrapper._actual_func_name = new_binding.actual_func_name
    wrapper._mangled_name = new_binding.mangled_name
    wrapper._group_key = new_binding.group_key
    wrapper._compile_suffix = new_binding.compile_suffix
    wrapper._effect_suffix = new_binding.effect_suffix
    wrapper._is_compiled = True

    # The compiler lowers calls to this wrapper via handle_call. It must be a
    # fresh closure capturing the new wrapper, not a copy of the existing one.
    def handle_call(visitor, func_ref, args, node):
        from ..call_normalization import lower_compile_handle_call
        return lower_compile_handle_call(wrapper, visitor, func_ref, args, node)

    wrapper.handle_call = handle_call

    def get_effect_specialized(target_effect_suffix, effect_overrides):
        if wrapper._binding.effect_suffix == target_effect_suffix:
            return wrapper
        return materialize_specialization(
            wrapper, target_effect_suffix, effect_overrides)

    wrapper.get_effect_specialized = get_effect_specialized


def _try_reuse_cached_wrapper(
    output_manager, group_key, func, wrapper,
    compile_suffix, effect_suffix, registration_identity, node, *, native_symbol,
):
    """Reuse registered bindings. Object and dependency reuse belongs to flush."""
    group = output_manager._all_groups.get(group_key)
    if group is None:
        return None

    # Helper – locate an existing wrapper whose binding matches the
    # requested signature.
    def _find_match():
        for existing in group.get('all_wrappers', []):
            binding = getattr(existing, '_binding', getattr(existing, '_state', None))
            if binding is None:
                continue
            if (
                binding.original_name == func.__name__
                and binding.actual_func_name == native_symbol
                and binding.compile_suffix == compile_suffix
                and binding.effect_suffix == effect_suffix
            ):
                return existing, binding
        return None, None

    existing, binding = _find_match()
    if existing is not None and binding.registration_identity != registration_identity:
        logger.error(
            f"Function specialization collision for '{func.__name__}': "
            'signature, body or compile-time inputs differ; use distinct suffixes',
            node=node, exc_type=TypeError)
    if existing is not None:
        _clone_binding_to_wrapper(binding, existing, wrapper)
        output_manager.add_wrapper_to_group(group_key, wrapper)
        return wrapper

    return None
