"""
Null Builder - for compile-time evaluation without IR generation.

This builder is used during type resolution and other compile-time operations
where no actual IR should be generated. Any attempt to generate IR will raise
a CompileTimeOnlyError.
"""

from typing import Any, List, Optional

from .abstract import AbstractBuilder
from .llvm_constants import LLVMConstantOperations


class CompileTimeOnlyError(TypeError):
    """Raised when runtime IR generation is attempted in compile-time context.
    
    This error indicates that an expression in a type annotation or other
    compile-time context requires runtime evaluation, which is not allowed.
    """
    pass


class NullBuilder(LLVMConstantOperations, AbstractBuilder):
    """No-op builder for compile-time evaluation.
    
    This builder raises CompileTimeOnlyError for any IR-generating operation.
    It's used during type resolution where we want to reuse visit_expression
    but catch any accidental IR generation.
    
    Usage:
        # Save current builder
        original_builder = visitor.builder
        try:
            visitor.builder = NullBuilder()
            value_ref = visitor.visit_expression(annotation)
            # Process value_ref...
        except CompileTimeOnlyError as e:
            raise TypeError(f"Type annotation requires runtime: {e}")
        finally:
            visitor.builder = original_builder
    """
    
    def _raise_error(self, operation: str) -> None:
        """Raise CompileTimeOnlyError for the given operation."""
        raise CompileTimeOnlyError(
            f"Cannot perform '{operation}' during compile-time evaluation. "
            f"This expression requires runtime IR generation."
        )
    
    def _evaluate(self, operation, *operands, **kwargs):
        result = self.fold_constant(operation, operands, kwargs)
        if result is None:
            self._raise_error(operation)
        return result

    # ========== Arithmetic Operations ==========
    
    def add(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("add", lhs, rhs)
    
    def sub(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("sub", lhs, rhs)
    
    def mul(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("mul", lhs, rhs)
    
    def sdiv(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("sdiv", lhs, rhs)
    
    def udiv(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("udiv", lhs, rhs)
    
    def srem(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("srem", lhs, rhs)
    
    def urem(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("urem", lhs, rhs)
    
    def fadd(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("fadd", lhs, rhs)
    
    def fsub(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("fsub", lhs, rhs)
    
    def fmul(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("fmul", lhs, rhs)
    
    def fdiv(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("fdiv", lhs, rhs)
    
    def frem(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("frem", lhs, rhs)

    # ========== Bitwise Operations ==========
    
    def and_(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("and_", lhs, rhs)
    
    def or_(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("or_", lhs, rhs)
    
    def xor(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("xor", lhs, rhs)
    
    def shl(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("shl", lhs, rhs)
    
    def ashr(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("ashr", lhs, rhs)
    
    def lshr(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("lshr", lhs, rhs)

    # ========== Checked Arithmetic (LLVM intrinsics) ==========

    def sadd_with_overflow(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("sadd_with_overflow", lhs, rhs)

    def ssub_with_overflow(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("ssub_with_overflow", lhs, rhs)

    def smul_with_overflow(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("smul_with_overflow", lhs, rhs)

    def uadd_with_overflow(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("uadd_with_overflow", lhs, rhs)

    def usub_with_overflow(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("usub_with_overflow", lhs, rhs)

    def umul_with_overflow(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("umul_with_overflow", lhs, rhs)

    # ========== Comparison Operations ==========
    
    def icmp_signed(self, op: str, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("icmp_signed", op, lhs, rhs)
    
    def icmp_unsigned(self, op: str, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("icmp_unsigned", op, lhs, rhs)
    
    def fcmp_ordered(self, op: str, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("fcmp_ordered", op, lhs, rhs)
    
    def fcmp_unordered(self, op: str, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("fcmp_unordered", op, lhs, rhs)
    
    # ========== Memory Operations ==========
    
    def alloca(self, typ: Any, size: Any = None, name: str = "") -> Any:
        self._raise_error("alloca")
    
    def load(self, ptr: Any, name: str = "", align: Any = None) -> Any:
        self._raise_error("load")
    
    def store(self, value: Any, ptr: Any, align: Any = None) -> Any:
        self._raise_error("store")
    
    def gep(self, ptr: Any, indices: List[Any], inbounds: bool = False, name: str = "") -> Any:
        return self._evaluate("gep", ptr, indices, inbounds=inbounds)
    
    # ========== Type Conversion ==========
    
    def trunc(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._evaluate("trunc", value, typ)
    
    def zext(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._evaluate("zext", value, typ)
    
    def sext(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._evaluate("sext", value, typ)
    
    def fptrunc(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._evaluate("fptrunc", value, typ)
    
    def fpext(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._evaluate("fpext", value, typ)
    
    def fptosi(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._evaluate("fptosi", value, typ)
    
    def fptoui(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._evaluate("fptoui", value, typ)
    
    def sitofp(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._evaluate("sitofp", value, typ)
    
    def uitofp(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._evaluate("uitofp", value, typ)
    
    def ptrtoint(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._evaluate("ptrtoint", value, typ)
    
    def inttoptr(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._evaluate("inttoptr", value, typ)
    
    def bitcast(self, value: Any, typ: Any, name: str = "") -> Any:
        return self._evaluate("bitcast", value, typ)
    
    # ========== Control Flow ==========
    
    def branch(self, target: Any) -> Any:
        self._raise_error("branch")
    
    def cbranch(self, cond: Any, truebr: Any, falsebr: Any) -> Any:
        self._raise_error("cbranch")

    def indirect_branch(self, address, destinations):
        self._raise_error("indirect_branch")
    
    def switch(self, value: Any, default: Any) -> Any:
        self._raise_error("switch")
    
    def ret(self, value: Any = None) -> Any:
        self._raise_error("ret")
    
    def ret_void(self) -> Any:
        self._raise_error("ret_void")
    
    def unreachable(self) -> Any:
        self._raise_error("unreachable")

    def store_nontemporal(self, value, ptr, align, volatile=False):
        self._raise_error("store_nontemporal")

    def aggregate_value(self, pc_type, values, node, context, *, emitter=None):
        from .composite_values import aggregate_value
        return aggregate_value(self, pc_type, values, node, context)

    def union_value(self, pc_type, member, name, node, context, constant_only, *, emitter=None):
        from .composite_values import union_value
        return union_value(self, pc_type, member, name, node, context, constant_only)

    def vector_value(self, pc_type, lanes, context, *, emitter=None):
        from .composite_values import vector_value
        return vector_value(self, pc_type, lanes, context)

    def alloca_in_entry(self, typ, name):
        self._raise_error("alloca_in_entry")

    def require_atomic_alignment(self, ptr, alignment, name, node):
        self._raise_error("require_atomic_alignment")

    def trap(self) -> Any:
        self._raise_error("trap")
    
    # ========== PHI and Select ==========
    
    def phi(self, typ: Any, name: str = "") -> Any:
        self._raise_error("phi")
    
    def select(self, cond: Any, lhs: Any, rhs: Any, name: str = "") -> Any:
        return self._evaluate("select", cond, lhs, rhs)
    
    # ========== Function Calls ==========
    
    def call(self, fn: Any, args: List[Any], name: str = "",
             return_type_hint: Any = None, arg_type_hints: List[Any] = None,
             cconv: Optional[str] = None, *, native_abi=None) -> Any:
        return self._evaluate("call", fn, args)
    
    def call_inline_asm(self, assembly, constraints, args, *, return_type,
                        side_effect=True, element_types=None, fallthrough=None,
                        targets=(), name=""):
        self._raise_error("call_inline_asm")

    # ========== Aggregate Operations ==========
    
    def extract_value(self, agg: Any, idx: Any, name: str = "") -> Any:
        return self._evaluate("extract_value", agg, idx)
    
    def insert_value(self, agg: Any, value: Any, idx: Any, name: str = "") -> Any:
        return self._evaluate("insert_value", agg, value, idx)
    
    # ========== Block Management ==========
    # These are allowed in compile-time context (no-op)
    
    def create_block(self, name):
        self._raise_error("create_block")

    @property
    def block(self) -> Any:
        """Return None - no current block in compile-time context."""
        return None
    
    def position_at_start(self, block: Any) -> None:
        """No-op in compile-time context."""
        pass
    
    def position_at_end(self, block: Any) -> None:
        """No-op in compile-time context."""
        pass
    
    def position_before(self, instr: Any) -> None:
        """No-op in compile-time context."""
        pass
    
    def position_after(self, instr: Any) -> None:
        """No-op in compile-time context."""
        pass
    
    # ========== Misc ==========
    
    def neg(self, value: Any, name: str = "") -> Any:
        return self._evaluate("neg", value)
    
    def fneg(self, value: Any, name: str = "") -> Any:
        return self._evaluate("fneg", value)
    
    def not_(self, value: Any, name: str = "") -> Any:
        return self._evaluate("not_", value)

    def va_start(self, name: str = "va_list") -> Any:
        self._raise_error("va_start")

    def va_arg(self, va_list_ptr: Any, pc_type: Any, name: str = "") -> Any:
        self._raise_error("va_arg")

    def va_end(self, va_list_ptr: Any) -> None:
        self._raise_error("va_end")
