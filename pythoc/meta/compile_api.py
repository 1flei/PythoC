"""
Compilation APIs for meta-generated code.

This module provides compile_ast(), compile_generated(), and compile_artifact()
which reuse the existing @compile lifecycle (wrapper creation, group key,
output manager, native loading) but start from AST/GeneratedFunction instead
of a decorated Python function.
"""

import ast
import copy
import inspect
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Set, Union

from ..compiler import LLVMCompiler
from ..context import (
    FunctionBindingState, INHERIT_EFFECT_SUFFIX, capture_compile_context,
    resolve_effect_suffix,
)
from ..session import CompileSession
from ..registry import FunctionInfo, get_unified_registry
from ..build.output_manager import get_output_manager
from ..decorators.compile import get_compiler, _make_compile_callback, materialize_specialization
from ..decorators.visible import definition_names
from ..utils.naming import normalize_suffix, registration_inputs
from ..utils.path_utils import build_directory, sanitize_filename, get_build_paths
from ..logger import logger
from ..source import SourceLocation, anchor_generated_ast

from .generated import GeneratedFunction, MetaArtifact


def _definition_bindings(fn_ast, user_globals):
    names = definition_names(None, fn_ast)
    user_globals = {name: user_globals[name] for name in names
                    if name in (user_globals or {})}
    from .._inline.definition_bindings import materialize_definition_symbols
    fn_ast, symbol_values = materialize_definition_symbols(fn_ast, user_globals)
    user_globals.update(symbol_values)
    return fn_ast, user_globals


def compile_ast(
    fn_ast,
    *,
    param_types=None,
    return_type=None,
    name=None,
    suffix=None,
    autosuffix=False,
    attrs=None,
    linkage=None,
    visibility=None,
    _native_abi=None,
    source_file=None,
    source_code=None,
    start_line=1,
    user_globals=None,
    debug_source=None,
    effect_suffix=INHERIT_EFFECT_SUFFIX,
    effect_scope=None,
    group_key=None,
    copy_ast=True,
    debug=False,
):
    """Compile an ast.FunctionDef through the standard @compile lifecycle.

    This is a "headless @compile" -- it constructs the same wrapper, group key,
    FunctionInfo, compile_callback, and FunctionBindingState as the @compile
    decorator, but starts from a pre-built AST node instead of a decorated
    Python function.

    Args:
        fn_ast: An ast.FunctionDef node to compile.
        param_types: Dict mapping parameter names to pythoc type objects.
        return_type: Return type hint (a pythoc type object).
        name: Override the function name (applied to AST before compilation).
        suffix: Explicit compile_suffix for specialization.
        autosuffix: Specialize on the generated body, signature and external bindings.
        attrs: Set of LLVM function-level attributes.
        linkage: Linkage kind for the emitted definition (see @compile).
        visibility: Native symbol visibility for the emitted definition.
        source_file: Source file for grouping/diagnostics. If None, uses
            the caller's file.
        source_code: Source code string for diagnostics.
        start_line: Start line number for diagnostics.
        user_globals: Dict of symbols needed during compilation.
        debug_source: Optional debug source text.
        effect_suffix: Effect suffix for effect specialization.
        effect_scope: Effect scope override.

    Returns:
        A compiled wrapper function (same shape as @compile produces).
    """
    if not isinstance(fn_ast, ast.FunctionDef):
        call_site = logger.current_location() or SourceLocation.from_frame(sys._getframe(1))
        with logger.at_node(call_site):
            logger.error(
                f'compile_ast expects ast.FunctionDef, got {type(fn_ast).__name__}',
                exc_type=TypeError,
            )

    # Deep-copy the AST unless the caller guarantees ownership of a fresh node.
    if copy_ast:
        fn_ast = copy.deepcopy(fn_ast)

    if source_file is None:
        origin = logger.current_location() or SourceLocation.from_frame(sys._getframe(1))
        anchor_generated_ast(fn_ast, origin)
    ast.fix_missing_locations(fn_ast)

    # Apply name override
    if name is not None:
        fn_ast.name = name

    func_name = fn_ast.name
    if source_file is None:
        frame = inspect.currentframe()
        try:
            caller = frame.f_back
            source_file = caller.f_code.co_filename if caller else "<meta>"
        finally:
            del frame
    if source_file and source_file != "<meta>":
        source_file = os.path.realpath(source_file)
    diagnostic_source = (source_file, start_line - 1)

    from ..ir_helpers import validate_func_linkage, validate_symbol_visibility
    with logger.at_node(fn_ast, source=diagnostic_source):
        linkage = validate_func_linkage(linkage, fn_ast, func_name)
        visibility = validate_symbol_visibility(visibility, fn_ast)

    # #6: Debug dump — print the generated Python-like source for inspection.
    if debug:
        try:
            unparsed = ast.unparse(fn_ast)
            print("--- [pythoc debug] compile_ast: {} ---".format(func_name))
            print(unparsed)
            print("--- end ---")
        except Exception:
            print("--- [pythoc debug] compile_ast: {} (unparse failed) ---".format(
                func_name))

    param_type_hints = dict(param_types) if param_types else {}
    return_type_hint = return_type
    if return_type_hint is None:
        from ..builtin_entities.types import void
        return_type_hint = void

    fn_ast, user_globals = _definition_bindings(fn_ast, user_globals)

    fn_attrs = set(attrs) if attrs else set()

    from ..call_normalization import native_positional_parameters
    with logger.at_node(fn_ast, source=diagnostic_source):
        param_names = [arg.arg for arg in native_positional_parameters(fn_ast)]

    # Synthesize source_code from AST if not provided
    if source_code is None:
        try:
            source_code = ast.unparse(fn_ast)
        except Exception:
            source_code = "# meta-generated: {}".format(func_name)

    # Normalize suffixes
    if autosuffix:
        from ..autosuffix import automatic_suffix, check_options, definition_key

        with logger.at_node(fn_ast, source=diagnostic_source):
            check_options(suffix, fn_ast, group_key=group_key)
            key = definition_key(
                fn_ast, user_globals, param_type_hints, return_type_hint, fn_attrs,
                linkage=linkage, visibility=visibility, native_abi=_native_abi)
        suffix = automatic_suffix(source_file, (key,))
    compile_suffix = normalize_suffix(suffix)
    if group_key is not None and effect_suffix is INHERIT_EFFECT_SUFFIX:
        effect_suffix = group_key[3]
    effect_suffix = resolve_effect_suffix(effect_suffix)
    definition_context = capture_compile_context(effect_suffix)

    inputs = registration_inputs(compile_suffix, func_name, user_globals)
    # Content hash of the AST plus bakeable captured constants, so a
    # cache hit cannot reuse IR that folded a different Python value
    # (e.g. a process-local address) into a global initializer.
    from ..build.cache import fingerprint_function_content
    _content = fingerprint_function_content(fn_ast, inputs)
    _ast_content_hash = _content.digest

    # Build mangled name
    actual_func_name = func_name
    suffix_parts = []
    if compile_suffix:
        suffix_parts.append(compile_suffix)
    if effect_suffix:
        suffix_parts.append(effect_suffix)
    if suffix_parts:
        combined = '_'.join(suffix_parts)
        actual_func_name += '_' + combined
    mangled_name = actual_func_name if actual_func_name != func_name else None
    fn_ast.name = actual_func_name

    # Get compiler instance
    has_suffix = (
        compile_suffix is not None
        or effect_suffix is not None
        or group_key is not None
    )
    compiler = get_compiler(
        source_file=source_file,
        user_globals=user_globals,
        has_suffix=has_suffix,
    )

    # Register source
    registry = get_unified_registry()
    registry.register_function_source(source_file, func_name, source_code)

    # Build group key
    output_manager = get_output_manager()

    scope_name = None
    if effect_scope is not None:
        scope_name = effect_scope
    elif compile_suffix or effect_suffix:
        scope_name = "meta"

    safe_scope = sanitize_filename(scope_name) if scope_name else None
    safe_csuffix = sanitize_filename(compile_suffix) if compile_suffix else None
    safe_esuffix = sanitize_filename(effect_suffix) if effect_suffix else None

    if group_key is None:
        group_key = (source_file, safe_scope, safe_csuffix, safe_esuffix)
        identity_parts = (scope_name, compile_suffix, effect_suffix)
    else:
        group_source, group_scope, group_csuffix, group_esuffix = group_key
        identity_parts = (group_scope, group_csuffix, group_esuffix)
        group_source = os.path.realpath(group_source)
        if group_source != source_file:
            raise ValueError(
                'explicit group source must match source_file'
            )
        safe_scope = sanitize_filename(group_scope) if group_scope else None
        safe_csuffix = (
            sanitize_filename(group_csuffix) if group_csuffix else None
        )
        safe_esuffix = (
            sanitize_filename(group_esuffix) if group_esuffix else None
        )
        group_key = (
            source_file,
            safe_scope,
            safe_csuffix,
            safe_esuffix,
        )
    # Build output file paths
    if safe_scope or safe_csuffix or safe_esuffix:
        build_dir = build_directory(source_file)
        base = os.path.splitext(os.path.basename(source_file))[0]

        file_parts = [base]
        if safe_scope:
            file_parts.append(safe_scope)
        if safe_csuffix:
            file_parts.append(safe_csuffix)
        if safe_esuffix:
            file_parts.append(safe_esuffix)
        file_base = '.'.join(file_parts)

        os.makedirs(build_dir, exist_ok=True)
        ir_file = os.path.join(build_dir, "{}.ll".format(file_base))
        obj_file = os.path.join(build_dir, "{}.o".format(file_base))
        from ..utils.link_utils import get_shared_lib_extension
        so_file = os.path.join(
            build_dir, "{}{}".format(file_base, get_shared_lib_extension())
        )
    else:
        _, ir_file, obj_file, so_file = get_build_paths(source_file)

    from ..build.artifact_identity import verify_artifact_identity
    verify_artifact_identity(
        obj_file, so_file, scope=identity_parts[0],
        suffix=identity_parts[1], effect_suffix=identity_parts[2])
    # Create FunctionInfo
    func_info = FunctionInfo(
        name=func_name,
        source_file=source_file,
        ast_node=fn_ast,
        source_start_line=start_line,
        source_code=source_code,
        return_type_hint=return_type_hint,
        param_type_hints=param_type_hints,
        param_names=param_names,
        overload_enabled=False,
        fn_attrs=fn_attrs,
        linkage=linkage,
        visibility=visibility,
        native_abi=_native_abi,
    )

    from ..build.cache import function_registration_identity
    registration_identity = function_registration_identity(
        func_info, fn_ast, inputs, _content, output_manager.registration_labels)
    existing = next((item for item in output_manager.get_group_wrappers(group_key)
                     if item._binding.actual_func_name == actual_func_name), None)
    if existing is not None:
        if existing._binding.registration_identity != registration_identity:
            with logger.at_node(fn_ast, source=diagnostic_source):
                logger.error(
                    f"Function specialization collision for '{func_name}': "
                    'signature, body or compile-time inputs differ; use distinct suffixes',
                    node=fn_ast, exc_type=TypeError)
        return existing

    from ..python_call import create_compiled_callable, try_bind_installed_adapter

    def _owner(*_args, **_kwargs):
        raise RuntimeError('compiled function has no Python body')

    _owner.__name__ = func_name
    _owner.__qualname__ = func_name
    _owner.__module__ = user_globals.get('__name__', 'pythoc.meta')
    wrapper = create_compiled_callable(_owner)

    # Get or create group
    group = output_manager.get_or_create_group(
        group_key, compiler, ir_file, obj_file, so_file, source_file
    )
    compiler = group['compiler']

    # #1/#9: Store content hash for cache invalidation
    if _ast_content_hash:
        hashes = group.setdefault('_ast_content_hashes', [])
        hashes.append(_ast_content_hash)
        if _content.captured:
            output_manager.record_nested_captured_hash(_ast_content_hash)

    logger.debug("meta.compile_ast {}: group_key={}".format(func_name, group_key))

    binding_state = FunctionBindingState(
        compiler=compiler,
        so_file=so_file,
        source_file=source_file,
        mangled_name=mangled_name,
        original_name=func_name,
        actual_func_name=actual_func_name,
        group_key=group_key,
        compile_suffix=compile_suffix,
        registration_identity=registration_identity,
        captured_symbols=user_globals,
        referenced_names=frozenset(definition_names(None, fn_ast)),
        compilation_globals=dict(user_globals),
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
        return compile_ast(
            fn_ast, name=func_name, param_types=param_type_hints,
            return_type=return_type_hint, user_globals=st.captured_symbols,
            suffix=st.compile_suffix, attrs=fn_attrs, linkage=linkage,
            visibility=visibility,
            _native_abi=_native_abi,
            source_file=st.source_file, source_code=source_code, start_line=start_line,
            effect_suffix=effect_key, effect_scope=identity_parts[0])

    binding_state.specialize = specialize

    # Queue compilation and set state
    output_manager.queue_compilation(group_key, compile_callback, func_info)
    binding_state.is_template = False

    # Backward-compat aliases
    wrapper._so_file = binding_state.so_file
    wrapper._source_file = binding_state.source_file
    wrapper._compiler = binding_state.compiler
    wrapper._original_name = binding_state.original_name
    wrapper._actual_func_name = binding_state.actual_func_name
    wrapper._mangled_name = binding_state.mangled_name
    wrapper._group_key = binding_state.group_key
    wrapper._compile_suffix = binding_state.compile_suffix
    wrapper._effect_suffix = binding_state.effect_suffix

    output_manager.add_wrapper_to_group(group_key, wrapper)

    # Set up handle_call for cross-module calls
    def handle_call(visitor, func_ref, args, node):
        from ..call_normalization import lower_compile_handle_call
        return lower_compile_handle_call(wrapper, visitor, func_ref, args, node)

    wrapper.handle_call = handle_call

    def get_effect_specialized(target_effect_suffix, effect_overrides):
        if wrapper._binding.effect_suffix == target_effect_suffix:
            return wrapper
        return materialize_specialization(wrapper, target_effect_suffix, effect_overrides)

    wrapper.get_effect_specialized = get_effect_specialized
    wrapper._is_compiled = True
    try_bind_installed_adapter(wrapper)

    return wrapper


def _generated_globals(fn, user_globals):
    return {**(user_globals or {}), **(fn.required_globals or {})}


def compile_generated(
    fn,
    *,
    user_globals=None,
    suffix=None,
    autosuffix=False,
    source_file=None,
    group_key=None,
    attrs=None,
    effect_suffix=INHERIT_EFFECT_SUFFIX,
    debug=False,
):
    """Compile a GeneratedFunction through the standard lifecycle.

    This is a thin wrapper over compile_ast that extracts the AST and
    type hints from a GeneratedFunction.

    Args:
        fn: A GeneratedFunction instance.
        user_globals: Symbols needed during compilation.
        suffix: Compile suffix for specialization.
        autosuffix: Derive a shared suffix from the generated definition(s).
        source_file: Source file for grouping. If None, uses caller's file.
        group_key: Explicit group key (for artifact compilation).
        debug: If True, print the generated Python-like source before compiling.

    Returns:
        A compiled wrapper function.
    """
    call_site = logger.current_location() or SourceLocation.from_frame(sys._getframe(1))
    if not isinstance(fn, GeneratedFunction):
        with logger.at_node(call_site):
            logger.error(
                f'compile_generated expects GeneratedFunction, got {type(fn).__name__}',
                exc_type=TypeError,
            )

    # Synthesize source_file from caller if not provided.
    if source_file is None:
        if fn.source_file:
            source_file = fn.source_file
        else:
            frame = inspect.currentframe()
            try:
                caller = frame.f_back
                source_file = caller.f_code.co_filename if caller else "<meta>"
            finally:
                del frame

    func_def = fn.to_func_def(call_site=call_site)
    return compile_ast(
        func_def,
        param_types=fn.get_param_type_hints(),
        return_type=fn.get_return_type_hint(),
        user_globals=_generated_globals(fn, user_globals),
        suffix=suffix,
        autosuffix=autosuffix,
        attrs=set(fn.attrs or ()) | set(attrs or ()),
        source_file=source_file,
        source_code=fn.debug_source,
        start_line=fn.start_line,
        group_key=group_key,
        effect_suffix=effect_suffix,
        copy_ast=False,
        debug=debug,
    )


def compile_artifact(
    art,
    *,
    user_globals=None,
    suffix=None,
    autosuffix=False,
    source_file=None,
    attrs=None,
    effect_suffix=INHERIT_EFFECT_SUFFIX,
):
    """Compile all functions in a MetaArtifact.

    Helpers are compiled in declaration order, then the primary function.
    All share one compilation group. Each wrapper is progressively added
    to ``user_globals``, so helpers form a dependency chain and the primary
    can reference every helper.

    Args:
        art: A MetaArtifact instance.
        user_globals: Symbols needed during compilation.
        suffix: Compile suffix for specialization.
        autosuffix: Derive a shared suffix from the generated definition(s).
        source_file: Source file for grouping.

    Returns:
        The compiled wrapper for the primary function.
    """
    if not isinstance(art, MetaArtifact):
        raise TypeError(
            "compile_artifact expects MetaArtifact, got {}".format(
                type(art).__name__
            )
        )

    globals_to_use = dict(user_globals) if user_globals else {}
    if art.required_globals:
        globals_to_use.update(art.required_globals)

    origin = None
    if source_file is None:
        origin = logger.current_location() or SourceLocation.from_frame(sys._getframe(1))
        frame = inspect.currentframe()
        try:
            caller = frame.f_back
            source_file = caller.f_code.co_filename if caller else "<meta>"
        finally:
            del frame

    # Compile helpers before their consumer.
    all_funcs = list(art.helpers)
    primary = art.primary
    if isinstance(primary, GeneratedFunction):
        all_funcs.append(primary)
    elif isinstance(primary, ast.FunctionDef):
        all_funcs.append(primary)

    if autosuffix:
        from ..autosuffix import automatic_suffix, check_options, definition_key
        from ..builtin_entities.types import void

        check_options(suffix, origin or SourceLocation.from_frame(sys._getframe(1)))
        # Compute the group identity before registering any member. Helpers
        # are internal references, not independent external specializations.
        keys = []
        members = set()
        for fn in all_funcs:
            if isinstance(fn, GeneratedFunction):
                syntax = fn.to_func_def()
                symbols = _generated_globals(fn, globals_to_use)
                internal = members.difference(fn.required_globals or ())
                params = fn.get_param_type_hints()
                result = fn.get_return_type_hint()
                options = set(fn.attrs or ()) | set(attrs or ())
            else:
                syntax, symbols = fn, globals_to_use
                internal = members
                params, result, options = {}, None, attrs
            syntax, symbols = _definition_bindings(syntax, symbols)
            with logger.at_node(syntax, source=(source_file, 0)):
                keys.append(definition_key(
                    syntax, symbols, params, result if result is not None else void,
                    options, members=internal))
            members.add(fn.name)
        suffix = automatic_suffix(os.path.realpath(source_file), tuple(keys))

    primary_wrapper = None
    for fn in all_funcs:
        if isinstance(fn, GeneratedFunction):
            w = compile_generated(
                fn,
                user_globals=globals_to_use,
                suffix=suffix,
                source_file=source_file,
                attrs=attrs,
                effect_suffix=effect_suffix,
            )
            globals_to_use[fn.name] = w
        elif isinstance(fn, ast.FunctionDef):
            syntax = fn
            if origin is not None:
                syntax = copy.deepcopy(fn)
                anchor_generated_ast(syntax, origin)
            w = compile_ast(
                syntax,
                user_globals=globals_to_use,
                suffix=suffix,
                source_file=source_file,
                attrs=attrs,
                effect_suffix=effect_suffix,
            )
            globals_to_use[fn.name] = w
        else:
            raise TypeError(
                "Unsupported artifact member type: {}".format(type(fn).__name__)
            )
        if fn is primary:
            primary_wrapper = w

    return primary_wrapper
