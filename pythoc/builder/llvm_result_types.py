"""LLVM result types for captured builder operations."""

from typing import Any, Optional

from llvmlite import ir


def _value_type(value: Any) -> Optional[ir.Type]:
    return getattr(value, "type", None)


def infer_result_type(op: str, args: tuple, kwargs: dict, *, module=None) -> Optional[ir.Type]:
    """Compute the LLVM type of a builder call result without executing it.

    Returns None for void operations (store, branch, ret, etc.).
    """
    module_context = module.context if module is not None else None

    # Arithmetic: result type = type of first operand
    if op in ('add', 'sub', 'mul', 'sdiv', 'udiv', 'srem', 'urem',
              'fadd', 'fsub', 'fmul', 'fdiv', 'frem',
              'and_', 'or_', 'xor', 'shl', 'ashr', 'lshr'):
        return _value_type(args[0])

    # Checked arithmetic: result is a struct {T, i1} where T = type of first operand
    if op in ('sadd_with_overflow', 'ssub_with_overflow', 'smul_with_overflow',
              'uadd_with_overflow', 'usub_with_overflow', 'umul_with_overflow'):
        t = _value_type(args[0])
        if t is None:
            return None
        return ir.LiteralStructType([t, ir.IntType(1)])

    if op in ('icmp_signed', 'icmp_unsigned', 'fcmp_ordered', 'fcmp_unordered'):
        operand = _value_type(args[1])
        bit = ir.IntType(1)
        return ir.VectorType(bit, operand.count) if isinstance(operand, ir.VectorType) else bit

    # Memory
    if op == 'alloca':
        # alloca(typ, ...) -> ptr to typ
        return ir.PointerType(args[0])

    if op in ('load', 'load_volatile'):
        # load(ptr) -> ptr.type.pointee
        ptr_type = _value_type(args[0])
        if ptr_type and isinstance(ptr_type, ir.PointerType):
            return ptr_type.pointee
        return None

    if op in ('load_atomic', 'load_atomic_volatile'):
        typ = kwargs.get('typ')
        if typ is not None:
            return typ
        ptr_type = _value_type(args[0])
        if ptr_type and isinstance(ptr_type, ir.PointerType):
            return ptr_type.pointee
        return None

    if op in ('atomic_rmw', 'atomic_rmw_volatile'):
        return _value_type(args[2])

    if op in ('cmpxchg', 'cmpxchg_volatile'):
        value_type = _value_type(args[2])
        if value_type is None:
            return None
        return ir.LiteralStructType([value_type, ir.IntType(1)])

    if op in ('store', 'store_volatile', 'store_nontemporal',
              'store_atomic', 'store_atomic_volatile'):
        return None

    # GEP
    if op == 'gep':
        ptr_type = _value_type(args[0])
        indices = args[1]
        if ptr_type is None:
            return None
        # Walk the type through each index
        current_type = ptr_type
        for i, idx in enumerate(indices):
            if isinstance(current_type, ir.PointerType):
                current_type = current_type.pointee
            elif isinstance(current_type, ir.ArrayType):
                current_type = current_type.element
            elif isinstance(current_type, (ir.LiteralStructType, ir.IdentifiedStructType)):
                # Index must be a constant
                if isinstance(idx, ir.Constant):
                    field_idx = int(idx.constant)
                    if hasattr(current_type, 'elements'):
                        elements = current_type.elements
                    elif hasattr(current_type, 'gep'):
                        elements = current_type.elements
                    else:
                        return ir.PointerType(ir.IntType(8))
                    if field_idx < len(elements):
                        current_type = elements[field_idx]
                    else:
                        return ir.PointerType(ir.IntType(8))
                else:
                    return ir.PointerType(ir.IntType(8))
            else:
                return ir.PointerType(ir.IntType(8))
        return ir.PointerType(current_type)

    # Casts: result type = target type (2nd arg)
    if op in ('trunc', 'zext', 'sext', 'fptrunc', 'fpext',
              'fptosi', 'fptoui', 'sitofp', 'uitofp',
              'bitcast', 'inttoptr', 'ptrtoint'):
        return args[1]  # The target type

    # C ABI varargs
    if op == 'va_start':
        return ir.PointerType(ir.IntType(8))  # returns i8*
    if op == 'va_arg':
        return args[1].get_llvm_type(module_context)
    if op == 'va_end':
        return None

    if op == 'call_inline_asm':
        return_type = kwargs['return_type'].get_llvm_type(module_context)
        return None if isinstance(return_type, ir.VoidType) else return_type

    # Call
    if op == 'call':
        # If return_type_hint is provided, use its LLVM type (ABI coercion may
        # change the actual return type from the LLVM function signature)
        return_type_hint = kwargs.get('return_type_hint')
        if return_type_hint is not None and hasattr(return_type_hint, 'get_llvm_type'):
            fn = args[0] if args else None
            if module_context is None and fn is not None and hasattr(fn, 'module') and fn.module:
                module_context = fn.module.context

            if module_context is not None:
                try:
                    ret = return_type_hint.get_llvm_type(module_context)
                    if isinstance(ret, ir.VoidType):
                        return None
                    return ret
                except (Exception, SystemExit):
                    pass

            try:
                ret = return_type_hint.get_llvm_type(None)
                if isinstance(ret, ir.VoidType):
                    return None
                return ret
            except (Exception, SystemExit):
                pass
            # Fall through to function type inference

        fn = args[0]
        fn_type = _value_type(fn)
        if fn_type is None:
            return None
        # fn might be Function (type is PointerType(FunctionType))
        # or a function pointer (PointerType(FunctionType))
        if isinstance(fn_type, ir.PointerType) and isinstance(fn_type.pointee, ir.FunctionType):
            ret = fn_type.pointee.return_type
        elif isinstance(fn_type, ir.FunctionType):
            ret = fn_type.return_type
        else:
            # Try .function_type attribute (ir.Function has this)
            if hasattr(fn, 'function_type'):
                ret = fn.function_type.return_type
            else:
                return None
        if isinstance(ret, ir.VoidType):
            return None
        return ret

    # PHI
    if op == 'phi':
        return args[0]  # phi(typ) -> typ

    # Select
    if op == 'select':
        return _value_type(args[1])  # select(cond, a, b) -> type of a

    # Aggregate ops
    if op == 'extract_value':
        agg_type = _value_type(args[0])
        idx = args[1]
        if agg_type and hasattr(agg_type, 'elements'):
            if isinstance(idx, (list, tuple)):
                t = agg_type
                for i in idx:
                    if hasattr(t, 'elements'):
                        t = t.elements[i]
                    else:
                        return None
                return t
            else:
                return agg_type.elements[idx]
        return None

    if op == 'insert_value':
        return _value_type(args[0])  # Same type as aggregate

    # Vector ops
    if op == 'extract_element':
        vec_type = _value_type(args[0])
        if vec_type is not None and isinstance(vec_type, ir.VectorType):
            return vec_type.element
        return None

    if op == 'insert_element':
        return _value_type(args[0])  # Same vector type as input

    if op == 'shuffle_vector':
        elem_vec = _value_type(args[0])
        mask_type = _value_type(args[2])
        if (elem_vec is not None and isinstance(elem_vec, ir.VectorType)
                and mask_type is not None and isinstance(mask_type, ir.VectorType)):
            return ir.VectorType(elem_vec.element, mask_type.count)
        return None

    # Unary
    if op in ('neg', 'fneg', 'not_'):
        return _value_type(args[0])

    # Control flow: void
    if op in ('branch', 'cbranch', 'ret', 'ret_void', 'unreachable', 'switch'):
        return None

    # Block management: void
    if op in ('position_at_end', 'position_at_start', 'position_before', 'position_after'):
        return None

    # Unknown op: try to return None (void)
    return None
