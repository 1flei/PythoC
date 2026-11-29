"""
Callable Lowering - resolve @compile wrappers to LLVM IR function references.

This module owns the "Python wrapper object -> IR symbol" resolution path:
1. Let the effect system decide if the wrapper should be swapped
2. Read wrapper metadata (_binding, _func_info)
3. Template materialization
4. Group dependency recording
5. LLVM function declaration in the target module

This is NOT type conversion (value -> value). It is symbol introduction:
a high-level Python wrapper is lowered to a concrete IR declaration.
This module has no knowledge of effect internals.
"""

import inspect
from typing import Optional, TYPE_CHECKING
from llvmlite import ir

from .valueref import ValueRef, wrap_value
from .logger import logger

if TYPE_CHECKING:
    from .registry import FunctionInfo
    from .context import FunctionBindingState


def _get_binding(wrapper):
    """Extract FunctionBindingState from a wrapper."""
    return getattr(wrapper, '_binding', getattr(wrapper, '_state', None))


def emit_direct_call(visitor, target, args, node, attrs):
    """Apply the known declaration's control flow around a normal func call."""
    result = target.type_hint.handle_call(visitor, target, args, node)
    if attrs and 'noreturn' in attrs:
        visitor.builder.unreachable()
    return result


def lower_compile_wrapper(
    wrapper,
    module: ir.Module,
    caller_group_key: Optional[tuple] = None,
    node=None,
) -> ValueRef:
    """Lower a @compile wrapper to an LLVM function pointer ValueRef.

    Performs the full resolution chain:
    1. Effect resolution (may swap wrapper for a specialized version)
    2. Read wrapper metadata
    3. Template materialization if needed
    4. Record group dependency (caller -> callee)
    5. Declare or find the function in the target LLVM module

    Args:
        wrapper: The @compile-decorated wrapper object
        module: Target LLVM module for the declaration
        caller_group_key: Caller's group key for dependency recording
        node: AST node for error reporting

    Returns:
        ValueRef(kind='pointer', type_hint=func[param_types..., return_type])
    """
    # --- Step 1: Use the wrapper's lexical binding as-is.  Effect-specialized
    # imports are already specialized during planning/import; codegen must not
    # create new effect groups from the current compilation context.

    # --- Step 2: Read wrapper metadata ---
    binding_state = _get_binding(wrapper)
    if binding_state is None:
        logger.error(
            "Function '{}' missing binding metadata".format(
                getattr(wrapper, '__name__', wrapper)
            ),
            node=node, exc_type=NameError,
        )

    func_info = getattr(wrapper, '_func_info', None)
    if not func_info:
        logger.error(
            f"Function '{binding_state.original_name}' missing _func_info attribute",
            node=node, exc_type=NameError,
        )

    actual_func_name = (
        func_info.mangled_name if func_info.mangled_name
        else binding_state.original_name
    )

    # --- Step 3: Template materialization ---
    _ensure_materialized(func_info)

    # --- Step 4: Record group dependency ---
    _record_dependency(func_info, binding_state, caller_group_key)

    # --- Step 5: Declare or find function in module ---
    ir_func = _declare_or_get(func_info, actual_func_name, module, node)

    ir_func._pc_python_callable = wrapper
    return wrap_value(ir_func, kind='pointer', type_hint=func_info.callable_pc_type)


def get_compile_time_callable(value_ref, node):
    """Recover identity only from a Python callable or a direct symbol."""
    if value_ref.is_python_value():
        target = value_ref.get_python_value()
    elif isinstance(value_ref.value, ir.Function):
        target = getattr(value_ref.value, '_pc_python_callable', None)
    else:
        target = None
    if not callable(target):
        logger.error('predicate must be a compile-time callable; '
                     'runtime function pointers have no static identity',
                     node=node, exc_type=TypeError)
    return getattr(target, '_original_func', target)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ensure_materialized(func_info):
    """If the callee is still a template, materialize the default version."""
    callee_w = func_info.wrapper if func_info else None
    callee_binding = _get_binding(callee_w) if callee_w else None
    if callee_binding and callee_binding.is_template:
        from .decorators.compile import materialize_specialization, DEFAULT_EFFECT_KEY
        materialize_specialization(callee_w, DEFAULT_EFFECT_KEY, {})


def _record_dependency(func_info, binding_state, caller_group_key):
    """Record group dependency (caller -> callee).

    Always recorded, even for effect-implementation callables.  This is
    important on Windows where DLL link-time needs the dependency graph.
    """
    callee_wrapper = getattr(func_info, 'wrapper', None) if func_info else None
    callee_binding = _get_binding(callee_wrapper) if callee_wrapper else None
    callee_group_key = (
        callee_binding.group_key if callee_binding else None
    ) or (binding_state.group_key if binding_state else None)

    if (caller_group_key and callee_group_key
            and caller_group_key != callee_group_key):
        # Resolve implicit output channels through the binding's session.
        session = getattr(binding_state, 'session', None)
        if session is None:
            raise RuntimeError(
                "FunctionBindingState has no compile session: bindings must "
                "be created through @compile inside an active session "
                "(pythoc.init() or 'with CompileSession():')"
            )

        from .build.deps import get_dependency_tracker
        from .effect_graph import node_id_from_group_key
        from .build.output_manager import get_output_manager
        # Lazily create on the binding's own session, not the caller's.
        token = session.activate()
        try:
            dep_tracker = session.dependency_tracker or get_dependency_tracker()
            om = session.output_manager or get_output_manager()
        finally:
            session.deactivate(token)
        dep_tracker.record_group_dependency(
            caller_group_key, callee_group_key, "function_ref"
        )

        # --- Record edge in EffectGraph for effect propagation ---
        effect_graph = getattr(om, '_effect_graph', None)
        if effect_graph is not None:
            caller_node = node_id_from_group_key(caller_group_key)
            callee_node = node_id_from_group_key(callee_group_key)
            effect_graph.add_edge(caller_node, callee_node)


def _declare_or_get(func_info, actual_func_name, module, node=None):
    """Get existing or declare new ir.Function in the module."""
    existing = module.globals.get(actual_func_name)
    if existing is not None:
        if getattr(existing, '_pc_native_abi', None) != func_info.native_abi:
            logger.error(f"Conflicting native signature for '{actual_func_name}'",
                         node=node, exc_type=TypeError)
        return existing

    # Rebind quoted (string) pointees against the callee's own visible
    # namespaces and the session registry, so the declaration here matches
    # the definition in the callee's module.
    from .type_resolver import TypeResolver
    TypeResolver.resolve_signature_types(func_info)

    param_types = []
    for param_name in func_info.param_names:
        param_type = func_info.param_type_hints.get(param_name)
        if param_type is None or not hasattr(param_type, 'get_llvm_type'):
            logger.error(
                f"Parameter '{param_name}' of function '{actual_func_name}' "
                f"has no valid PC type (got {param_type!r})",
                node=node, exc_type=TypeError,
            )
        param_types.append(param_type)

    return_type = func_info.return_type_hint
    if return_type is None or not hasattr(return_type, 'get_llvm_type'):
        logger.error(
            f"Return type of function '{actual_func_name}' "
            f"has no valid PC type (got {return_type!r})",
            node=node, exc_type=TypeError,
        )
    from .builder import LLVMBuilder
    func_wrapper = LLVMBuilder().declare_function(
        module, actual_func_name, param_types, return_type,
        var_arg=bool(func_info.has_llvm_varargs),
        native_abi=func_info.native_abi,
    )
    ir_func = func_wrapper.ir_function
    if func_info.visibility is not None:
        from .ir_helpers import llvm_symbol_prefix
        ir_func.linkage = llvm_symbol_prefix(None, func_info.visibility)

    # Apply function-level attributes for cross-module optimization
    from .llvm_extensions import _add_function_attributes
    attrs = func_info.fn_attrs - {'ssp', 'sspreq', 'sspstrong'}
    _add_function_attributes(ir_func, attrs)

    return ir_func


# ---------------------------------------------------------------------------
# Extern wrapper lowering
# ---------------------------------------------------------------------------

def extern_callable_type(extern_wrapper, node=None):
    """Project an extern declaration to its PythoC callable type."""
    signature = extern_wrapper._extern_config.get('signature')
    param_type_map = dict(extern_wrapper.param_types)
    fixed_params = []
    varargs_name = None

    for param in signature.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            varargs_name = param.name
            continue
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            logger.error(
                f"Extern function '{extern_wrapper.func_name}' does not support **kwargs",
                node=node, exc_type=TypeError,
            )
        param_type = param_type_map.get(param.name)
        if param_type is None:
            logger.error(
                f"Extern function '{extern_wrapper.func_name}': parameter '{param.name}' "
                "has no type annotation",
                node=node, exc_type=TypeError,
            )
        fixed_params.append((param.name, param_type))

    from .builtin_entities.func import func as func_type_cls
    from .builtin_entities.types import void
    ret_type = extern_wrapper.return_type if extern_wrapper.return_type is not None else void
    callable_items = tuple(fixed_params) + ((None, ret_type),)
    callable_pc_type = func_type_cls.handle_type_subscript(callable_items, node=node)
    callable_pc_type._native_abi = extern_wrapper.native_abi
    callable_pc_type.calling_convention = extern_wrapper.calling_convention
    if varargs_name is not None and callable_pc_type.calling_convention != 'cdecl':
        logger.error('Variadic extern functions require the cdecl calling convention',
                     node=node, exc_type=TypeError)
    if varargs_name is not None:
        callable_pc_type.has_llvm_varargs = True
        callable_pc_type.param_names = [name for name, _ in fixed_params] + [varargs_name]
    return callable_pc_type, fixed_params, varargs_name

def lower_extern_wrapper(
    extern_wrapper,
    module: ir.Module,
    caller_group_key: Optional[tuple] = None,
    node=None,
) -> ValueRef:
    """Lower an @extern wrapper to an LLVM function pointer ValueRef.

    This is the extern counterpart of lower_compile_wrapper.  It declares the
    extern symbol in the current LLVM module (with var_arg flag if applicable)
    and returns a ValueRef typed as func[fixed_params..., return_type].

    After this, the value can be called through func.handle_call just like
    any @compile function pointer.

    Args:
        extern_wrapper: The ExternFunctionWrapper object.
        module: Target LLVM module.
        caller_group_key: Caller's group key for dependency recording.
        node: AST node for error reporting.

    Returns:
        ValueRef(kind='pointer', type_hint=func[param_types..., return_type])
    """
    func_name = extern_wrapper.func_name
    # The C symbol name may differ from the Python function name when the
    # wrapper uses @extern(name='...') to avoid identifier collisions.
    c_name = getattr(extern_wrapper, 'c_name', func_name)
    callable_pc_type, _, varargs_name = extern_callable_type(extern_wrapper, node)
    convention = (
        'x86_stdcallcc'
        if callable_pc_type.calling_convention == 'stdcall' else 'ccc'
    )
    native_abi = callable_pc_type._native_abi
    if native_abi is not None:
        convention = native_abi.convention
    existing = module.globals.get(c_name)
    if existing is not None:
        if not isinstance(existing, ir.Function):
            logger.error(f"Extern function '{c_name}' names a data symbol",
                         node=node, exc_type=TypeError)
        if (existing.calling_convention or 'ccc') != convention:
            logger.error(f"Conflicting calling convention for '{c_name}'",
                         node=node, exc_type=TypeError)

    from .builder import LLVMBuilder

    func_wrapper = LLVMBuilder().declare_function(
        module, c_name, callable_pc_type.param_types, callable_pc_type.return_type,
        var_arg=varargs_name is not None, existing_func=existing, is_extern=True,
        native_abi=native_abi,
    )
    ir_func = func_wrapper.ir_function
    ir_func.calling_convention = convention
    attrs = extern_wrapper.config.get('attrs') or ()
    if ir_func.is_declaration:
        from .ir_helpers import llvm_symbol_prefix, merge_native_declaration
        merge_native_declaration(ir_func, extern_wrapper.weak, extern_wrapper.visibility,
                                 attrs, node)
        linkage = 'extern_weak' if extern_wrapper.weak else None
        ir_func.linkage = llvm_symbol_prefix(linkage, extern_wrapper.visibility)
    for attr in attrs:
        ir_func.attributes.add(attr)

    # --- Record link library dependency ---
    lib = extern_wrapper.lib
    if lib and ir_func.is_declaration:
        # Global registry — used by the linker to determine -l flags
        from .registry import get_unified_registry
        get_unified_registry().add_link_library(lib)
        # Group-level deps — for precise dependency tracking
        if caller_group_key:
            from .build.deps import get_dependency_tracker
            get_dependency_tracker().record_extern_dependency(
                caller_group_key, [lib],
            )

    return wrap_value(ir_func, kind='pointer', type_hint=callable_pc_type)
