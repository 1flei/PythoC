from llvmlite import ir

from .base import BuiltinType
from ..logger import logger


# Function type
class func(BuiltinType):
    """Function type - function pointer, using func[param_types..., return_type]."""
    _size_bytes = 8  # Function pointer is 8 bytes (64-bit)
    _is_signed = False
    _is_pointer = True
    _is_function_type = True
    param_types = None   # Tuple of parameter types (T1, T2, ...)
    param_names = None   # Optional names in parameter order
    return_type = None   # Return type
    has_varargs = False  # Whether the function was declared with *args: T
    has_llvm_varargs = False  # Whether the function uses bare LLVM/C varargs
    has_kwargs = False   # Whether the function was declared with **kwargs: T
    calling_convention = 'cdecl'
    _native_abi = None

    @classmethod
    def _get_parameter_names(cls):
        """Return signature parameter names, including unnamed slots."""
        stored = cls.param_names or ()
        return tuple((stored[index] or None) if index < len(stored) else None
                     for index in range(len(cls.param_types or ())))

    @classmethod
    def get_name(cls) -> str:
        if cls.param_types is not None and cls.return_type is not None:
            param_strs = []
            stored_param_names = cls._get_parameter_names()
            for index, param_type in enumerate(cls.param_types):
                if hasattr(param_type, 'get_name'):
                    type_name = param_type.get_name()
                elif hasattr(param_type, '__name__'):
                    type_name = param_type.__name__
                else:
                    type_name = str(param_type)

                param_name = stored_param_names[index]
                if param_name:
                    param_strs.append(f'{param_name}: {type_name}')
                else:
                    param_strs.append(type_name)

            if hasattr(cls.return_type, 'get_name'):
                ret_name = cls.return_type.get_name()
            elif hasattr(cls.return_type, '__name__'):
                ret_name = cls.return_type.__name__
            else:
                ret_name = str(cls.return_type)

            if param_strs:
                return f'func[{", ".join(param_strs)}, {ret_name}]'
            return f'func[{ret_name}]'
        return 'func'

    @classmethod
    def get_llvm_type(cls, module_context=None) -> ir.Type:
        """Get C ABI lowered LLVM function pointer type."""
        from ..type_graph import prepare_type
        prepare_type(cls)
        return ir.PointerType(cls.get_function_type(module_context))

    @classmethod
    def get_ctypes_type(cls):
        """Get ctypes function pointer type for FFI.

        Returns CFUNCTYPE for typed function pointers, c_void_p for untyped.
        """
        import ctypes
        if cls._native_abi is not None:
            return ctypes.c_void_p

        if cls.param_types is None or cls.return_type is None:
            return ctypes.c_void_p

        # Get return ctypes type
        if hasattr(cls.return_type, 'get_ctypes_type'):
            ret_ctype = cls.return_type.get_ctypes_type()
        else:
            ret_ctype = None

        # Get parameter ctypes types
        param_ctypes = []
        for param_type in cls.param_types:
            if hasattr(param_type, 'get_ctypes_type'):
                param_ctypes.append(param_type.get_ctypes_type())
            else:
                param_ctypes.append(ctypes.c_void_p)

        prototype = ctypes.CFUNCTYPE
        if cls.calling_convention == 'stdcall':
            import sys
            if sys.platform != 'win32':
                raise TypeError('Python stdcall function pointers require Windows')
            prototype = ctypes.WINFUNCTYPE
        return prototype(ret_ctype, *param_ctypes)

    @classmethod
    def can_be_called(cls) -> bool:
        return True  # func type can be called (represents function pointers)

    @classmethod
    def handle_call(cls, visitor, func_ref, args, node):
        """Handle function pointer call

        This is called when we have a func-typed value that needs to be called.
        The value can be:
        1. A function pointer variable (alloca) - need to load it first
        2. A direct function pointer value (from expression)

        Args:
            visitor: AST visitor
            func_ref: ValueRef of the function pointer
            args: Pre-evaluated arguments (actual call arguments)
            node: ast.Call node

        Returns:
            ValueRef with call result
        """
        from ..valueref import ensure_ir, read_value_carrier, wrap_value

        # Get the function pointer from func_ref
        # func_ref comes from visit_Name which already loads the alloca,
        # so func_ref.value is the loaded function pointer (not the alloca).
        # Use ensure_ir to get the underlying value (works with both ir.Value and VReg).
        func_ptr = ensure_ir(func_ref)

        # Get parameter and return types from this func type
        if cls.param_types is None or cls.return_type is None:
            logger.error("Function pointer has incomplete type", node=node, exc_type=TypeError)

        fn_type = getattr(func_ptr, 'function_type', None)
        is_varargs = bool(
            fn_type and getattr(fn_type, 'var_arg', False)
        ) or bool(cls.has_llvm_varargs)

        # All paths preserve packed carriers and normalize raw collectors,
        # including a raw singleton whose count matches the lowered ABI.
        if not is_varargs and (cls.has_varargs or cls.has_kwargs):
            from ..call_normalization import normalize_typed_collectors
            args = normalize_typed_collectors(
                args, cls.param_types,
                has_varargs=cls.has_varargs,
                has_kwargs=cls.has_kwargs,
            )

        if not is_varargs and len(args) != len(cls.param_types):
            import ast as _ast
            logger.error(
                f"Function expects {len(cls.param_types)} arguments, got {len(args)}: "
                f"{_ast.unparse(node) if node is not None else '?'}",
                node=node,
                exc_type=TypeError,
            )

        if is_varargs and len(args) < len(cls.param_types):
            logger.error(
                f"Function expects at least {len(cls.param_types)} arguments, got {len(args)}",
                node=node, exc_type=TypeError)

        # Type conversion for fixed arguments
        converted_args = []
        for arg, target_pc_type in zip(args, cls.param_types):
            if cls._native_abi is not None:
                arg = read_value_carrier(arg, visitor.builder, target_pc_type)
            converted = visitor.implicit_coercer.coerce(arg, target_pc_type, node)
            converted_args.append(ensure_ir(converted))

        # For varargs functions, pass remaining arguments beyond the fixed
        # params. Apply C default argument promotions (i8/i16 -> i32, f32 -> f64).
        # Compile-time Python constants (e.g. sizeof/offsetof results) that carry
        # a preferred PC type are materialized to that type so they are passed as
        # real varargs values instead of zero-sized pyconst placeholders.
        arg_type_hints = list(cls.param_types)
        if is_varargs:
            for extra_arg in args[len(cls.param_types):]:
                promoted = (cls._promote_vararg(visitor, extra_arg, node)
                            if cls._native_abi is None else extra_arg)
                converted_args.append(ensure_ir(promoted))
                arg_type_hints.append(promoted.type_hint)

        # Call the function pointer - pass return_type_hint and arg_type_hints for ABI coercion
        logger.debug(
            f"func.handle_call: calling {getattr(func_ptr, 'name', func_ptr)}, "
            f"args={len(converted_args)}, return_type={cls.return_type}"
        )
        logger.debug(
            f"func.handle_call: func_ptr.function_type={getattr(func_ptr, 'function_type', None)}"
        )
        logger.debug(
            f"func.handle_call: converted_args types="
            f"{[str(getattr(a, 'type', '?')) for a in converted_args]}"
        )
        result = visitor.builder.call(
            func_ptr,
            converted_args,
            return_type_hint=cls.return_type,
            arg_type_hints=arg_type_hints,
            cconv='x86_stdcallcc' if cls.calling_convention == 'stdcall' else None,
            native_abi=cls._native_abi,
        )
        # Wrap result with return type hint (tracking happens in visit_expression)
        return wrap_value(result, kind="value", type_hint=cls.return_type, source_node=node)

    @staticmethod
    def _promote_vararg(visitor, arg, node):
        from .types import i8, ptr
        from ..callable_lowering import lower_compile_wrapper, lower_extern_wrapper
        from ..type_converter import get_base_type
        from ..type_descriptor import array_decay_type, default_argument_promotion
        from ..valueref import wrap_value

        if arg.is_python_value():
            value = arg.get_python_value()
            if isinstance(value, str):
                return wrap_value(visitor._create_string_constant(value),
                                  kind="value", type_hint=ptr[i8])
            if getattr(value, '_is_compiled', False):
                return lower_compile_wrapper(value, visitor.module, visitor.current_group_key,
                                             node=node)
            if getattr(value, '_is_extern', False):
                return lower_extern_wrapper(value, visitor.module, visitor.current_group_key,
                                            node=node)
            arg = arg.get_pc_type().promote_to_default_pc_type(node)

        pc_type = arg.type_hint
        if getattr(get_base_type(pc_type), 'dimensions', None) is not None:
            target = array_decay_type(pc_type)
        else:
            target = default_argument_promotion(pc_type)
        return visitor.implicit_coercer.coerce(arg, target, node) if target is not None else arg

    @classmethod
    def get_function_type(cls, module_context=None):
        """Get the C ABI lowered LLVM function type (not pointer)."""
        if cls.param_types is None:
            logger.error('Function values require a specialized func[...] type',
                         exc_type=TypeError)
        if cls._native_abi is not None:
            from ..builder.llvm_c_builder import native_function_type

            return native_function_type(
                cls.param_types, cls.return_type, module_context, cls.has_llvm_varargs,
            )
        from ..builder.abi import get_target_abi

        signature = get_target_abi().classify_signature(
            cls.param_types, cls.return_type, module_context, var_arg=cls.has_llvm_varargs,
        )
        return signature.function_type(cls.has_llvm_varargs)

    @classmethod
    def map_type_components(cls, mapper):
        if cls.param_types is None:
            return cls
        original = (*cls.param_types, cls.return_type)
        resolved = tuple(mapper(value) for value in original)
        if all(a is b for a, b in zip(original, resolved)):
            return cls
        names = (*cls._get_parameter_names(), None)
        result = cls.handle_type_subscript(tuple(zip(names, resolved)), node=None)
        result.calling_convention = cls.calling_convention
        result.has_varargs = cls.has_varargs
        result.has_llvm_varargs = cls.has_llvm_varargs
        result.has_kwargs = cls.has_kwargs
        result._native_abi = cls._native_abi
        return result

    @classmethod
    def normalize_subscript_items(cls, items, node):
        """Read function parameters and the final return type as separate items."""
        from ..literal_protocol import extract_subscript_items

        return tuple(
            cls._normalize_single_item(item, node=node)
            for item in extract_subscript_items(items)
        )

    @classmethod
    def handle_type_subscript(cls, items, node):
        """Handle type subscript with normalized items for func

        Args:
            items: Normalized tuple of (Optional[str], type), with the LAST item as return type

        Returns:
            func subclass with param_types, param_names, and return_type set
        """
        import builtins
        from ..literal_protocol import is_sequence_carrier

        if not isinstance(items, builtins.tuple):
            items = (items,)
        if len(items) == 0:
            logger.error("func requires at least a return type: func[return_type]", node=node, exc_type=TypeError)

        # Last item is return type
        *param_items, ret_item = items
        _ret_name_opt, return_type = ret_item
        from ..type_descriptor import validate_member_names, validate_type_argument
        from .types import void
        if _ret_name_opt is not None:
            logger.error('func return type cannot have a parameter name', node=node, exc_type=TypeError)
        return_type = void if return_type is None else return_type
        validate_type_argument(return_type, 'func return', node=node)
        if is_sequence_carrier(return_type):
            logger.error(
                "func return type must be a type, not a sequence literal",
                node=node,
                exc_type=TypeError,
            )

        # Parse parameters
        param_types = []
        param_names = []
        has_any_name = False
        for name_opt, ptype in param_items:
            if is_sequence_carrier(ptype):
                logger.error(
                    "func parameter type must be a type, not a sequence literal",
                    node=node,
                    exc_type=TypeError,
                )
            validate_type_argument(ptype, 'func parameter', allow_void=False, node=node)
            param_types.append(ptype)
            param_names.append(name_opt)
            if name_opt is not None:
                has_any_name = True
        validate_member_names(param_names, 'func', node=node)
        if not has_any_name:
            param_names = None

        # Build type name
        param_strs = []
        for i, ptype in enumerate(param_types):
            pname = param_names[i] if param_names else None
            type_str = getattr(ptype, 'get_name', lambda: str(ptype))()
            if pname:
                param_strs.append(f"{pname}: {type_str}")
            else:
                param_strs.append(type_str)
        ret_str = getattr(return_type, 'get_name', lambda: str(return_type))()
        type_name = f'func[{", ".join(param_strs + [ret_str])}]' if param_strs else f'func[{ret_str}]'
        return type(
            type_name,
            (cls,),
            {
                '_pc_specialized': True,
                'param_types': builtins.tuple(param_types),
                'param_names': param_names,
                'return_type': return_type,
            },
        )
