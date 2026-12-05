from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Sequence, TYPE_CHECKING, Union, Any as AnyType
from llvmlite import ir
import ast
from .logger import logger
from .type_check import is_struct_type, is_enum_type

if TYPE_CHECKING:
    from typing import Any


_UNSET = object()


def extract_constant_index(index_value: 'ValueRef', node,
                           context: str = "subscript") -> int:
    """Extract constant integer index from a ValueRef for subscript operations.
    
    This function handles compile-time constant index extraction for operations like:
    - struct[i], union[i], enum[i] (requires compile-time constant)
    - varargs[i] (requires compile-time constant)
    
    Args:
        index_value: ValueRef containing the index value
        context: Description of the subscript context for error messages
        node: Source subscript expression
    
    Returns:
        int: Python integer constant value
    
    Raises:
        TypeError: If index is not a constant (runtime value) or not an integer
    
    Usage:
        index_value = visitor.visit_expression(node.slice)
        idx = extract_constant_index(index_value, node, "struct subscript")
        field = struct._field_types[idx]
    """
    if index_value.is_python_value():
        # PythonType - extract Python object
        py_obj = index_value.type_hint.get_python_object()
        if not isinstance(py_obj, int):
            logger.error(f"{context} index must be an integer, got {type(py_obj).__name__}",
                         node=node, exc_type=TypeError)
        return py_obj
    
    # LLVM value - must be ir.Constant
    index_ir = index_value.value
    if not isinstance(index_ir, ir.Constant):
        logger.error(f"{context} index must be a constant, got runtime value",
                     node=node, exc_type=TypeError)
    
    # Extract constant value
    const_val = index_ir.constant
    if not isinstance(const_val, int):
        logger.error(
            f"{context} index must be an integer constant, got {type(const_val).__name__}",
            node=node, exc_type=TypeError,
        )
    
    return const_val

@dataclass(init=False)
class ValueRef:
    """Wrapper around LLVM IR value or Python value with type metadata.
    
    Enhanced to support both PC types (LLVM IR) and Python types (Python objects).
    Supports unified lvalue/rvalue by optionally carrying address alongside value.
    
    Attributes:
        _kind: Internal storage tag.
        value: Union[ir.Value, Any] - LLVM IR value for PC types, Python object for Python types
        type_hint: Language-level type information (PC type or PythonType)
                   This is the single source of truth for type information.
                   LLVM types are derived from this via get_llvm_type().
        _address: Optional backend place for lvalue operations
                  When present, enables use in both lvalue and rvalue contexts
        source_node: original AST node for debugging (optional)
        var_name: Optional variable name for linear tracking (lvalue only)
        linear_path: Field path within the CFG owner (binding or temporary)
        linear_owner_id: Identity in the existing CFG ownership state
    """
    _kind: str
    value: Union[ir.Value, AnyType]  # Changed from ir_value to value
    type_hint: AnyType  # PC type or PythonType (BuiltinEntity subclass)
    _address: Optional[ir.Value] = None  # Backend place for lvalue operations
    source_node: Optional[ast.AST] = None  # Source AST node
    var_name: Optional[str] = None  # Variable name for linear tracking
    linear_path: Optional[tuple] = None  # Index path for linear tracking
    linear_owner_id: Optional[int] = None
    _storage: AnyType = None

    def __init__(self,
                 kind: str,
                 value: Union[ir.Value, AnyType],
                 type_hint: AnyType,
                 address: Optional[ir.Value] = None,
                 source_node: Optional[ast.AST] = None,
                 var_name: Optional[str] = None,
                 linear_path: Optional[tuple] = None,
                 linear_owner_id: Optional[int] = None,
                 storage: AnyType = None):
        self._kind = kind
        self.value = value
        self.type_hint = type_hint
        self._address = address
        self.source_node = source_node
        self.var_name = var_name
        self.linear_path = linear_path
        self.linear_owner_id = linear_owner_id
        self._storage = storage
        self.__post_init__()
    
    def __post_init__(self):
        """Validate ValueRef after initialization."""
        # There must be a type hint
        if self.type_hint is None:
            raise ValueError("type_hint must be provided")
        # CRITICAL: Prevent double-wrapping ValueRef
        if isinstance(self.value, ValueRef):
            raise TypeError(
                f"BUG: ValueRef.value is another ValueRef (double-wrapping detected). "
                f"inner.kind={self.value._kind}, inner.type_hint={self.value.type_hint}, "
                f"outer.kind={self._kind}, outer.type_hint={self.type_hint}"
            )
        if self._kind != 'python':
            from .type_resolver import TypeResolver
            # Taking a place's address does not require its storage layout.
            resolved_type = TypeResolver.resolve_type(
                self.type_hint, freeze=True, required=self._kind != 'address',
            )
            if resolved_type is not None:
                self.type_hint = resolved_type
            if self.is_python_value():
                # The type determines the value. Retain the actual place, if any.
                self._address = self.get_place()
                self.value = self.type_hint.get_python_object()
                self._kind = 'python'

    @property
    def kind(self):
        raise AttributeError(
            "ValueRef.kind is internal; use predicates like "
            "is_python_value(), is_pcvalue(), is_pointer_typed(), or has_place()."
        )

    @property
    def address(self):
        raise AttributeError(
            "ValueRef.address is internal; use has_place(), get_place(), or require_place()."
        )
    
    # Backward compatibility property
    @property
    def ir_value(self) -> ir.Value:
        """Backward-compatible accessor for LLVM IR value.
        
        Raises TypeError if this is a Python value.
        """
        if self.is_python_value():
            raise TypeError(
                f"Cannot get ir_value from Python type {self.type_hint.get_name() if hasattr(self.type_hint, 'get_name') else self.type_hint}"
            )
        return self.get_ir_value()
    
    def is_python_value(self) -> bool:
        """Check if this ValueRef holds a Python value."""
        # Check kind first - if explicitly marked as python, trust it
        if self._kind == "python":
            return True
        # Otherwise check type_hint
        if self.type_hint and hasattr(self.type_hint, 'is_python_type'):
            return self.type_hint.is_python_type()
        return False

    def is_pyconst(self) -> bool:
        """Check if this ValueRef is a compile-time Python constant."""
        return self.is_python_value()

    def is_pcvalue(self) -> bool:
        """Check if this ValueRef is a runtime/backend value."""
        return not self.is_python_value()
    
    def is_llvm_value(self) -> bool:
        """Check if this ValueRef holds an LLVM IR value."""
        return self.is_pcvalue()

    def try_get_constant(self):
        """Read an immediate value without materializing a load."""
        if self.is_python_value():
            return True, self.get_python_value()
        if self.has_storage():
            return False, None
        raw = getattr(self.value, 'constant', _UNSET)
        return (False, None) if raw is _UNSET else (True, raw)
    
    def get_python_value(self) -> AnyType:
        """Get the Python value.
        
        Raises TypeError if this is an LLVM value.
        """
        if not self.is_python_value():
            raise TypeError(
                f"Cannot get Python value from LLVM type {self.type_hint.get_name() if hasattr(self.type_hint, 'get_name') else self.type_hint}"
            )
        return self.value

    @property
    def type(self) -> ir.Type:
        """Backward-compatible type accessor.
        
        Returns LLVM type for PC types, raises error for Python types.
        """
        if self.is_python_value():
            raise TypeError(
                f"Python type {self.type_hint.get_name() if hasattr(self.type_hint, 'get_name') else self.type_hint} has no LLVM type"
            )
        return self.get_llvm_type()

    def unwrap(self) -> ir.Value:
        """Get underlying LLVM IR value.
        
        Raises TypeError if this is a Python value.
        """
        if self.is_python_value():
            raise TypeError(
                f"Cannot unwrap Python value to LLVM IR"
            )
        return self.get_ir_value()

    def is_pointer(self) -> bool:
        """Check if this is a pointer-typed value.
        Prefer BuiltinType semantics when available, fallback to LLVM type.
        """
        return self.is_pointer_typed()

    def is_pointer_typed(self) -> bool:
        """Check if this pcvalue has pointer type."""
        if self.is_python_value():
            return False
        if self.type_hint is not None:
            # Explicit pointer flag on BuiltinType
            if hasattr(self.type_hint, '_is_pointer') and getattr(self.type_hint, '_is_pointer'):
                return True
        return isinstance(self.get_llvm_type(), ir.PointerType)

    def has_place(self) -> bool:
        """Check whether this value has addressable backend storage."""
        return self._kind == "address" or self._address is not None

    def is_place_only(self) -> bool:
        """Whether this reference carries an address without a loaded value."""
        place = self.get_place()
        return place is not None and self.value is place

    def has_storage(self) -> bool:
        """Check for non-addressable storage such as a bit field."""
        return self._storage is not None

    def get_storage_type(self):
        """Return the exact LLVM value type accepted by this storage."""
        if self.has_storage():
            return self._storage.llvm_type
        return self.require_place().type.pointee

    def store(self, builder, value, *, node=None):
        """Store through either addressable or projected field storage."""
        if self.has_storage():
            return self._storage.store(value, node=node)
        from .ir_helpers import safe_store
        return safe_store(builder, value, self.require_place(), self.type_hint,
                          node=node)

    def get_place(self) -> Optional[ir.Value]:
        """Get the backend place pointer/value used for lvalue operations."""
        if self._address is not None:
            return self._address
        if self._kind == "address":
            return self.value
        return None

    def require_place(self) -> ir.Value:
        """Get the backend place, raising if this ValueRef is not addressable."""
        place = self.get_place()
        if place is None:
            raise ValueError(f"ValueRef(kind={self._kind}) has no place")
        return place

    def clone(self,
              *,
              kind=_UNSET,
              value=_UNSET,
              type_hint=_UNSET,
              address=_UNSET,
              source_node=_UNSET,
              var_name=_UNSET,
              linear_path=_UNSET,
              linear_owner_id=_UNSET,
              storage=_UNSET) -> "ValueRef":
        """Copy this ValueRef and its attached compiler metadata."""
        cloned = ValueRef(
            kind=self._kind if kind is _UNSET else kind,
            value=self.value if value is _UNSET else value,
            type_hint=self.type_hint if type_hint is _UNSET else type_hint,
            address=self._address if address is _UNSET else address,
            source_node=self.source_node if source_node is _UNSET else source_node,
            var_name=self.var_name if var_name is _UNSET else var_name,
            linear_path=self.linear_path if linear_path is _UNSET else linear_path,
            storage=self._storage if storage is _UNSET else storage,
            linear_owner_id=(self.linear_owner_id if linear_owner_id is _UNSET
                             else linear_owner_id),
        )

        core_fields = {
            '_kind',
            'value',
            'type_hint',
            '_address',
            'source_node',
            'var_name',
            'linear_path',
            'linear_owner_id',
            '_storage',
        }
        for attr_name, attr_value in self.__dict__.items():
            if attr_name not in core_fields:
                setattr(cloned, attr_name, attr_value)

        return cloned

    def pointee(self) -> Optional[ir.Type]:
        """Get pointee type if this is a pointer."""
        if self.is_python_value():
            return None
        llvm_type = self.get_llvm_type()
        return llvm_type.pointee if isinstance(llvm_type, ir.PointerType) else None
    
    def get_llvm_type(self) -> ir.Type:
        """Get LLVM type for this value.
        
        Prioritizes actual IR value type over type_hint to ensure consistency.
        This avoids mismatches between IdentifiedStructType and LiteralStructType.
        Raises TypeError for Python types.
        """
        if self.is_python_value():
            raise TypeError(
                f"Python type {self.type_hint.get_name() if hasattr(self.type_hint, 'get_name') else self.type_hint} has no LLVM type"
            )
        if self.has_storage():
            return self._storage.llvm_type
        # Prioritize actual IR value type for consistency (only for IR values)
        if isinstance(self.value, ir.Value):
            return self.value.type
        # Support PCIR virtual registers (VReg, VRegPhi, VRegSwitch)
        if hasattr(self.value, 'type') and hasattr(self.value, 'id'):
            return self.value.type
        raise TypeError("Cannot determine LLVM type for value")

    # Common IR operations, always return ValueRef
    def load(self, builder: ir.IRBuilder, name: Optional[str] = None) -> "ValueRef":
        """Load value from pointer, preserving type information.
        
        Raises TypeError for Python values.
        """
        if self.is_python_value():
            raise TypeError("Cannot load from Python value")
        loaded = builder.load(self.unwrap(), name=name) if self.is_pointer() else self.unwrap()
        # Determine new type hint: if we loaded from a pointer, use its pointee BuiltinEntity when available
        new_type_hint = self.type_hint
        if self.is_pointer():
            pointee_hint = getattr(self.type_hint, 'pointee_type', None)
            if pointee_hint is not None:
                new_type_hint = pointee_hint
        return ValueRef(
            kind="value",
            value=loaded,
            type_hint=new_type_hint,
            source_node=self.source_node
        )

    def gep(self, builder: ir.IRBuilder, indices: Sequence[ir.Value], 
            result_type_hint: Optional['Any'] = None) -> "ValueRef":
        """Get element pointer, optionally updating type hint.
        
        Raises TypeError for Python values.
        """
        if self.is_python_value():
            raise TypeError("Cannot perform GEP on Python value")
        gep_val = builder.gep(self.unwrap(), indices, inbounds=True)
        return ValueRef(
            kind="value",
            value=gep_val,
            type_hint=result_type_hint or self.type_hint,
            source_node=self.source_node
        )

    def bitcast(self, builder: ir.IRBuilder, target_type: ir.Type,
                target_type_hint: Optional['Any'] = None) -> "ValueRef":
        """Bitcast to target type, optionally updating type hint.
        
        Raises TypeError for Python values.
        """
        if self.is_python_value():
            raise TypeError("Cannot bitcast Python value")
        casted = builder.bitcast(self.unwrap(), target_type)
        kind = self._kind if isinstance(target_type, ir.PointerType) else "value"
        return ValueRef(
            kind=kind, 
            value=casted,
            type_hint=target_type_hint or self.type_hint,
            source_node=self.source_node
        )
    
    def as_lvalue(self, node) -> "ValueRef":
        """Resolve the underlying address or projected storage for a write."""
        if self.has_storage():
            if not self._storage.mutable:
                logger.error('Cannot assign to a temporary bit field',
                             node=node, exc_type=ValueError)
            return self.clone()
        place = self.get_place()
        if place is None:
            logger.error('Assignment target is not an addressable value',
                         node=node, exc_type=ValueError)
        return self.clone(kind='address', value=place, address=place)
    
    def __repr__(self) -> str:
        """String representation with type."""
        type_str = ""
        if self.type_hint:
            type_name = self.type_hint.get_name() if hasattr(self.type_hint, 'get_name') else str(self.type_hint)
            type_str = f", type={type_name}"
        
        value_str = ""
        if self.is_python_value():
            value_str = f", py_value={repr(self.value)}"
        
        addr_str = ", +place" if self.has_place() else ""
        return f"ValueRef(kind={self._kind}{type_str}{value_str}{addr_str})"

    def is_struct_value(self):
        return is_struct_type(self.type_hint)

    def is_undefined_pcvalue(self) -> bool:
        """Check whether this ValueRef is an LLVM undefined runtime value."""
        if not self.is_pcvalue() or self.has_place():
            return False
        return (
            isinstance(self.value, ir.Constant)
            and hasattr(self.value, "constant")
            and self.value.constant == ir.Undefined
        )

    def get_pc_type(self):
        if self._kind == 'python':
            if hasattr(self.type_hint, 'is_python_type') and self.type_hint.is_python_type():
                return self.type_hint
            from .builtin_entities.python_type import pyconst
            return pyconst[self.value]
        return self.type_hint

    def get_ir_value(self) -> ir.Value:
        if self.is_python_value():
            # Return empty struct {} for pyconst (zero-sized type)
            return ir.Constant(ir.LiteralStructType([]), [])
        if self.has_storage():
            return self._storage.load()
        return self.value


def ensure_ir(value: Union[ir.Value, ValueRef], visitor=None) -> ir.Value:
    """Return underlying ir.Value for either ValueRef or ir.Value.

    This function is backward compatible and works with both old and new ValueRef.
    Automatically promotes Python values to LLVM constants if possible.
    Also handles VReg objects from PCIR (returned as-is since they carry type info).

    Args:
        value: ValueRef or ir.Value to extract IR from
        visitor: Optional visitor for context (needed for string constants)
    """
    if isinstance(value, ValueRef):
        return value.get_ir_value()
    if isinstance(value, ir.Value):
        return value
    # Support PCIR virtual registers (VReg, VRegPhi, VRegSwitch)
    # They have a .type attribute like ir.Value but aren't ir.Value instances
    if hasattr(value, 'type') and hasattr(value, 'id'):
        return value
    raise TypeError(f"Cannot get IR value from {type(value)}")


def get_type(value: Union[ir.Value, ValueRef]):
    """Get LLVM type for either ValueRef or ir.Value.
    
    For ValueRef, derives from type_hint if available, otherwise from value.type.
    Raises TypeError for Python types.
    """
    if isinstance(value, ValueRef):
        return value.get_llvm_type()
    return value.type


def get_type_hint(value: ValueRef) -> Optional['Any']:
    """Get type hint from ValueRef if available."""
    if isinstance(value, ValueRef):
        return value.type_hint
    return None


# Backward compatibility alias
def get_pc_type(value: ValueRef) -> Optional['Any']:
    """Get type hint from ValueRef (backward compatibility)."""
    return get_type_hint(value)


def _infer_kind(value: Union[ir.Value, AnyType], 
                type_hint: Optional['Any'],
                address: Optional[ir.Value]) -> str:
    """Infer the kind of ValueRef based on value and type_hint.
    
    Inference rules:
    1. If address is provided -> 'address' (lvalue with address)
    2. If type_hint is a Python type -> 'python'
    3. If value is an ir.Value with pointer type -> 'pointer' or 'address'
    4. Otherwise -> 'value'
    
    Args:
        value: The value to wrap
        type_hint: Optional type hint
        address: Optional address for lvalue
    
    Returns:
        Inferred kind string
    """
    # Rule 1: If address is provided, it's an lvalue
    if address is not None:
        return 'address'
    
    # Rule 2: Check if type_hint indicates a Python type
    if type_hint is not None:
        if hasattr(type_hint, 'is_python_type') and type_hint.is_python_type():
            return 'python'
    
    # Rule 3: Check if value is an LLVM value or VReg (PCIR virtual register)
    if isinstance(value, ir.Value):
        if isinstance(value.type, ir.PointerType):
            return 'pointer'
        else:
            return 'value'

    # Rule 3b: VReg from PCIR (has .type and .id like ir.Value but isn't one)
    if hasattr(value, 'type') and hasattr(value, 'id'):
        if isinstance(value.type, ir.PointerType):
            return 'pointer'
        else:
            return 'value'

    # Rule 4: Non-LLVM value (Python object)
    # If we reach here without a Python type_hint, it's likely a Python value
    return 'python'


def wrap_python_constant(value: AnyType) -> ValueRef:
    """Wrap a compile-time Python value as a pyconst ValueRef."""
    from .builtin_entities.python_type import PythonType

    return wrap_value(
        value,
        kind='python',
        type_hint=PythonType.wrap(value, is_constant=True),
    )


def wrap_value(value: Union[ir.Value, AnyType],
               kind: Optional[str] = None, 
               type_hint: Optional['Any'] = None,
               address: Optional[ir.Value] = None,  # Address for lvalue operations
               source_node: Optional[ast.AST] = None,
               var_name: Optional[str] = None,  # Variable name for linear tracking
               linear_path: Optional[tuple] = None,  # Linear path for tracking
               linear_owner_id: Optional[int] = None,
               node: Optional[ast.AST] = None) -> ValueRef:  # Unique ID for ValueRef tracking
    """Wrap a value (LLVM IR or Python) in ValueRef with type information.
    
    Args:
        value: LLVM IR value for PC types, or Python object for Python types
        kind: Optional value kind ('address', 'value', 'python', 'pointer').
              If None, will be inferred from value and type_hint.
        type_hint: Optional language-level type information (BuiltinType or PythonType class)
        address: Optional address (pointer) for lvalue operations
        source_node: Optional source AST node for debugging
        var_name: Optional variable name for linear token tracking
        linear_path: Optional index path tuple for linear token tracking
        node: Optional AST node for error reporting
    
    Returns:
        ValueRef with type information
    """
    # CRITICAL: Prevent double-wrapping ValueRef
    if isinstance(value, ValueRef):
        raise TypeError(
            f"BUG: Attempting to wrap a ValueRef in another ValueRef. "
            f"value.kind={value._kind}, value.type_hint={value.type_hint}, "
            f"requested kind={kind}, requested type_hint={type_hint}"
        )

    # Infer kind if not provided
    if kind is None:
        kind = _infer_kind(value, type_hint, address)

    valid_kinds = {'address', 'value', 'python', 'pointer', 'varargs'}
    if kind not in valid_kinds:
        raise ValueError(f"Invalid kind: {kind}, must be one of {valid_kinds}")
    
    # address kind requires address field (except for special cases)
    if kind == "address" and address is None:
        raise ValueError("Address kind requires address")

    if kind == "value" and address is not None:
        raise ValueError("Value kind cannot have address")

    return ValueRef(
        kind=kind,
        value=value,
        type_hint=type_hint,
        address=address,
        source_node=source_node,
        var_name=var_name,
        linear_path=linear_path,
        linear_owner_id=linear_owner_id
    )


def read_rvalue(value_ref, builder, *, name=None, load_array=False):
    """Materialize a place once, retaining array addresses by default."""
    from .type_converter import get_base_type
    from .ir_helpers import safe_load
    if value_ref.has_storage():
        return wrap_value(value_ref.get_ir_value(), kind='value',
                          type_hint=value_ref.type_hint,
                          source_node=value_ref.source_node)
    if value_ref.is_python_value() or not value_ref.is_place_only():
        return value_ref
    base_type = get_base_type(value_ref.type_hint)
    if not load_array and getattr(base_type, 'dimensions', None) is not None:
        return value_ref
    place = value_ref.require_place()
    loaded = safe_load(builder, ensure_ir(place), value_ref.type_hint,
                       name=name or value_ref.var_name or '')
    return wrap_value(loaded, kind='address', type_hint=value_ref.type_hint,
                      address=place, source_node=value_ref.source_node,
                      var_name=value_ref.var_name, linear_path=value_ref.linear_path,
                      linear_owner_id=value_ref.linear_owner_id)


def read_value_carrier(value_ref, builder, carrier_type):
    """Read a by-value array when the destination requires an array value."""
    from .type_converter import get_base_type

    if getattr(get_base_type(carrier_type), 'dimensions', None) is not None:
        return read_rvalue(value_ref, builder, load_array=True)
    return value_ref
