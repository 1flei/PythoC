"""
Abstract Builder interface for code generation backends.

This defines the interface that all code generation backends must implement.
The interface mirrors llvmlite's ir.IRBuilder API for easy migration.
"""

from abc import ABC, abstractmethod
from typing import Any, List, Optional


class AbstractBuilder(ABC):
    """Abstract interface for code generation backends.
    
    This interface abstracts away the code generation backend, allowing:
    1. LLVM IR generation (LLVMBuilder)
    2. Compile-time evaluation without IR (NullBuilder)
    3. Future backends (C, MLIR, GPU, etc.)
    
    The API mirrors llvmlite's ir.IRBuilder for compatibility.
    """

    @abstractmethod
    def infer_result_type(self, operation, args, kwargs, *, module=None):
        """Return the captured result's type, or None for an operation without a value."""

    def can_fold_constant(self, operation, args):
        """Whether this operation can become constant as its operands become known."""
        return False

    def fold_constant(self, operation, args, kwargs):
        """Evaluate a pure operation without emission. Return None if it cannot fold."""
        return None

    def constant_key(self, value):
        """Return a hashable key for a known typed value, or None otherwise."""
        return None

    def constant_condition(self, value):
        """Read a known branch condition as True or False, or return None."""
        return None

    def project_storage(self, storage_type, path, indices):
        """Extend a private slot's member path, or return None if the access may alias."""
        return None

    def is_link_time_constant(self, value):
        """Whether this value can initialize static storage."""
        return False

    @abstractmethod
    def convert_float(self, value, target, *, source_unsigned=False,
                      target_unsigned=False, target_bool=False, emitter=None):
        """Convert to or from float, emitting runtime operations through emitter."""
    
    # ========== Arithmetic Operations ==========
    
    @abstractmethod
    def add(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Integer addition."""
        pass
    
    @abstractmethod
    def sub(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Integer subtraction."""
        pass
    
    @abstractmethod
    def mul(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Integer multiplication."""
        pass
    
    @abstractmethod
    def sdiv(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Signed integer division."""
        pass
    
    @abstractmethod
    def udiv(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Unsigned integer division."""
        pass
    
    @abstractmethod
    def srem(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Signed integer remainder."""
        pass
    
    @abstractmethod
    def urem(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Unsigned integer remainder."""
        pass
    
    @abstractmethod
    def fadd(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Floating-point addition."""
        pass
    
    @abstractmethod
    def fsub(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Floating-point subtraction."""
        pass
    
    @abstractmethod
    def fmul(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Floating-point multiplication."""
        pass
    
    @abstractmethod
    def fdiv(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Floating-point division."""
        pass
    
    @abstractmethod
    def frem(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Floating-point remainder."""
        pass

    # ========== Bitwise Operations ==========
    
    @abstractmethod
    def and_(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Bitwise AND."""
        pass
    
    @abstractmethod
    def or_(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Bitwise OR."""
        pass
    
    @abstractmethod
    def xor(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Bitwise XOR."""
        pass
    
    @abstractmethod
    def shl(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Shift left."""
        pass
    
    @abstractmethod
    def ashr(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Arithmetic shift right (sign-extending)."""
        pass
    
    @abstractmethod
    def lshr(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Logical shift right (zero-filling)."""
        pass

    # ========== Checked Arithmetic (LLVM intrinsics) ==========
    # These mirror llvmlite's `*_with_overflow` builders. Each returns an
    # aggregate {iN, i1} whose first field is the (possibly-wrapped) result
    # and whose second field is the overflow flag. Lower the aggregate with
    # extract_value(idx=0/1). Backends that cannot model LLVM intrinsics
    # (e.g. NullBuilder) may raise on use.

    @abstractmethod
    def sadd_with_overflow(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Signed integer addition with overflow detection -> {iN, i1}."""
        pass

    @abstractmethod
    def ssub_with_overflow(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Signed integer subtraction with overflow detection -> {iN, i1}."""
        pass

    @abstractmethod
    def smul_with_overflow(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Signed integer multiplication with overflow detection -> {iN, i1}."""
        pass

    @abstractmethod
    def uadd_with_overflow(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Unsigned integer addition with overflow detection -> {iN, i1}."""
        pass

    @abstractmethod
    def usub_with_overflow(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Unsigned integer subtraction with overflow detection -> {iN, i1}."""
        pass

    @abstractmethod
    def umul_with_overflow(self, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Unsigned integer multiplication with overflow detection -> {iN, i1}."""
        pass

    # ========== Comparison Operations ==========
    
    @abstractmethod
    def icmp_signed(self, op: str, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Signed integer comparison."""
        pass
    
    @abstractmethod
    def icmp_unsigned(self, op: str, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Unsigned integer comparison."""
        pass
    
    @abstractmethod
    def fcmp_ordered(self, op: str, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Ordered floating-point comparison."""
        pass
    
    @abstractmethod
    def fcmp_unordered(self, op: str, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Unordered floating-point comparison."""
        pass
    
    # ========== Memory Operations ==========
    
    @abstractmethod
    def alloca(self, typ: Any, size: Any = None, name: str = "") -> Any:
        """Allocate stack memory."""
        pass
    
    @abstractmethod
    def load(self, ptr: Any, name: str = "", align: Any = None) -> Any:
        """Load value from memory."""
        pass
    
    @abstractmethod
    def store(self, value: Any, ptr: Any, align: Any = None) -> Any:
        """Store value to memory."""
        pass

    @abstractmethod
    def store_nontemporal(self, value, ptr, align, volatile=False):
        """Store with a non-temporal memory hint."""

    @abstractmethod
    def aggregate_value(self, pc_type, values, node, context, *, emitter=None):
        """Construct an aggregate from typed fields or packed byte array contents."""

    @abstractmethod
    def union_value(self, pc_type, member, name, node, context, constant_only, *, emitter=None):
        """Construct the backing value of a selected union alternative."""

    @abstractmethod
    def vector_value(self, pc_type, lanes, context, *, emitter=None):
        """Construct a vector from its lane values."""

    @abstractmethod
    def require_atomic_alignment(self, ptr, alignment, name, node):
        """Reject a known misalignment or guard a runtime address."""
    
    def load_volatile(self, ptr: Any, name: str = "", align: Any = None) -> Any:
        """Emit an observable load; PCIR records this operation explicitly."""
        from ..ir_helpers import make_load_volatile
        return make_load_volatile(self.load(ptr, name=name, align=align))

    def store_volatile(self, value: Any, ptr: Any, align: Any = None) -> Any:
        """Emit an observable store; PCIR records this operation explicitly."""
        from ..ir_helpers import make_store_volatile
        return make_store_volatile(self.store(value, ptr, align=align))

    def load_atomic_volatile(self, *args, **kwargs):
        from ..ir_helpers import make_memory_volatile
        return make_memory_volatile(self.load_atomic(*args, **kwargs))

    def store_atomic_volatile(self, *args, **kwargs):
        from ..ir_helpers import make_memory_volatile
        return make_memory_volatile(self.store_atomic(*args, **kwargs))

    def atomic_rmw_volatile(self, *args, **kwargs):
        from ..ir_helpers import make_memory_volatile
        return make_memory_volatile(self.atomic_rmw(*args, **kwargs))

    def cmpxchg_volatile(self, *args, **kwargs):
        from ..ir_helpers import make_memory_volatile
        return make_memory_volatile(self.cmpxchg(*args, **kwargs))

    @abstractmethod
    def gep(self, ptr: Any, indices: List[Any], inbounds: bool = False, name: str = "") -> Any:
        """Get element pointer."""
        pass
    
    # ========== Type Conversion ==========
    
    @abstractmethod
    def trunc(self, value: Any, typ: Any, name: str = "") -> Any:
        """Truncate integer to smaller type."""
        pass
    
    @abstractmethod
    def zext(self, value: Any, typ: Any, name: str = "") -> Any:
        """Zero-extend integer to larger type."""
        pass
    
    @abstractmethod
    def sext(self, value: Any, typ: Any, name: str = "") -> Any:
        """Sign-extend integer to larger type."""
        pass
    
    @abstractmethod
    def fptrunc(self, value: Any, typ: Any, name: str = "") -> Any:
        """Truncate floating-point to smaller type."""
        pass
    
    @abstractmethod
    def fpext(self, value: Any, typ: Any, name: str = "") -> Any:
        """Extend floating-point to larger type."""
        pass
    
    @abstractmethod
    def fptosi(self, value: Any, typ: Any, name: str = "") -> Any:
        """Convert floating-point to signed integer."""
        pass
    
    @abstractmethod
    def fptoui(self, value: Any, typ: Any, name: str = "") -> Any:
        """Convert floating-point to unsigned integer."""
        pass
    
    @abstractmethod
    def sitofp(self, value: Any, typ: Any, name: str = "") -> Any:
        """Convert signed integer to floating-point."""
        pass
    
    @abstractmethod
    def uitofp(self, value: Any, typ: Any, name: str = "") -> Any:
        """Convert unsigned integer to floating-point."""
        pass
    
    @abstractmethod
    def ptrtoint(self, value: Any, typ: Any, name: str = "") -> Any:
        """Convert pointer to integer."""
        pass
    
    @abstractmethod
    def inttoptr(self, value: Any, typ: Any, name: str = "") -> Any:
        """Convert integer to pointer."""
        pass
    
    @abstractmethod
    def bitcast(self, value: Any, typ: Any, name: str = "") -> Any:
        """Bitcast between types of same size."""
        pass
    
    # ========== Control Flow ==========
    
    @abstractmethod
    def branch(self, target: Any) -> Any:
        """Unconditional branch."""
        pass
    
    @abstractmethod
    def cbranch(self, cond: Any, truebr: Any, falsebr: Any) -> Any:
        """Conditional branch."""
        pass

    @abstractmethod
    def indirect_branch(self, address, destinations):
        """Branch to an address within an explicit set of destinations."""
    
    @abstractmethod
    def switch(self, value: Any, default: Any) -> Any:
        """Switch statement."""
        pass
    
    @abstractmethod
    def ret(self, value: Any = None) -> Any:
        """Return from function."""
        pass
    
    @abstractmethod
    def ret_void(self) -> Any:
        """Return void from function."""
        pass
    
    @abstractmethod
    def unreachable(self) -> Any:
        """Mark code as unreachable."""
        pass

    @abstractmethod
    def trap(self) -> Any:
        """Terminate execution if control reaches the current block."""
        pass
    
    # ========== PHI and Select ==========
    
    @abstractmethod
    def phi(self, typ: Any, name: str = "") -> Any:
        """Create PHI node."""
        pass
    
    @abstractmethod
    def select(self, cond: Any, lhs: Any, rhs: Any, name: str = "") -> Any:
        """Select between two values based on condition."""
        pass
    
    # ========== Function Calls ==========
    
    @abstractmethod
    def call(self, fn: Any, args: List[Any], name: str = "",
             return_type_hint: Any = None, arg_type_hints: List[Any] = None,
             cconv: Optional[str] = None, *, native_abi=None) -> Any:
        """Call a function.
        
        Args:
            fn: Function to call
            args: Arguments to pass
            name: Optional name for the result
            return_type_hint: Optional PC type hint for return value
                             (used by LLVM backend for struct ABI unpacking)
        """
        pass
    
    @abstractmethod
    def call_inline_asm(self, assembly, constraints, args, *, return_type,
                        side_effect=True, element_types=None, fallthrough=None,
                        targets=(), name=""):
        """Emit inline assembly with typed operands and optional successors."""

    # ========== Aggregate Operations ==========
    
    @abstractmethod
    def extract_value(self, agg: Any, idx: Any, name: str = "") -> Any:
        """Extract a member with the type declared by its aggregate."""
        pass
    
    @abstractmethod
    def insert_value(self, agg: Any, value: Any, idx: Any, name: str = "") -> Any:
        """Insert value into aggregate."""
        pass
    
    # ========== Block Management ==========
    
    @property
    @abstractmethod
    def block(self) -> Any:
        """Get current basic block."""
        pass
    
    @abstractmethod
    def position_at_start(self, block: Any) -> None:
        """Position builder at start of block."""
        pass
    
    @abstractmethod
    def position_at_end(self, block: Any) -> None:
        """Position builder at end of block."""
        pass
    
    @abstractmethod
    def position_before(self, instr: Any) -> None:
        """Position builder before instruction."""
        pass
    
    @abstractmethod
    def position_after(self, instr: Any) -> None:
        """Position builder after instruction."""
        pass
    
    # ========== Misc ==========
    
    @abstractmethod
    def neg(self, value: Any, name: str = "") -> Any:
        """Negate integer value."""
        pass
    
    @abstractmethod
    def fneg(self, value: Any, name: str = "") -> Any:
        """Negate floating-point value."""
        pass
    
    @abstractmethod
    def not_(self, value: Any, name: str = "") -> Any:
        """Bitwise NOT."""
        pass

    # ========== C ABI Varargs ==========

    @abstractmethod
    def va_start(self, name: str = "va_list") -> Any:
        """Initialize a va_list for the current varargs function.

        Returns:
            An i8* pointer to the va_list.
        """
        pass

    @abstractmethod
    def va_arg(self, va_list_ptr: Any, pc_type: Any, name: str = "") -> Any:
        """Read the next argument from a va_list.

        Args:
            va_list_ptr: i8* pointer returned by va_start.
            pc_type: PythoC type to read.
            name: Optional SSA name.

        Returns:
            The extracted value.
        """
        pass

    @abstractmethod
    def va_end(self, va_list_ptr: Any) -> None:
        """Clean up a va_list."""
        pass
