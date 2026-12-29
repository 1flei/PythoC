"""
Enum builtin entity for PC

Provides Rust-style tagged unions with type annotation syntax:

@enum(i32)
class MyEnum:
    Variant1: i32 = 0      # explicit tag, has payload
    Variant2: f64          # auto tag (1), has payload
    Variant3: None         # no payload, auto tag (2)
    Variant4: ptr[i8] = 10 # explicit tag with jump

Memory layout: Always struct { tag_type, union[type...] }
- For variants with payload: union contains the actual types
- For variants without payload (None): union contains void (size 0)

Generates:
- Constants: MyEnum.Variant1, MyEnum.Variant2, etc. (integer tag values)
- Constructor: MyEnum(tag, payload) -> enum instance
"""
from __future__ import annotations

import ast
import sys
from typing import Any, Dict, List, Optional, Tuple

from .composite_base import CompositeType
from ..source import SourceLocation, class_namespace_key
from .types import i8, i32, i64, void
from .union import union as union_type
from ..valueref import ValueRef, wrap_value, extract_constant_index
from ..logger import logger


def _enum_declarations(cls, annotations, class_ast):
    """Read variant order and tags without executing payload annotations."""
    if class_ast is None:
        for name, annotation in annotations.items():
            yield name, annotation, cls.__dict__.get(name), None
        return
    for stmt in class_ast.body:
        if isinstance(stmt, ast.AnnAssign) and stmt.simple:
            name = stmt.target.id
            key = class_namespace_key(class_ast.name, name)
            yield name, annotations.get(key), cls.__dict__.get(key), stmt.annotation
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and not target.id.startswith('_'):
                    yield target.id, None, cls.__dict__[target.id], target
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Name):
            if not stmt.value.id.startswith('_'):
                yield stmt.value.id, None, None, stmt.value


def _create_enum_type(variants, tag_type, node, class_name=None):
    """Unified factory function to create enum types

    Args:
        variants: List of (name, payload_type, tag) tuples
        tag_type: Type for the tag field (e.g., i8, i32)
        class_name: Optional name for the enum class

    Returns:
        New EnumType subclass

    Also stores valid tag values for discriminant type semantics.
    """
    from ..type_descriptor import validate_member_names, validate_type_argument, strip_qualifiers
    from ..type_converter import get_base_type
    validate_type_argument(tag_type, 'enum tag', node=node)
    plain_tag = strip_qualifiers(tag_type)
    if (getattr(plain_tag, '_is_refined', False)
            or not getattr(plain_tag, '_is_integer', False)):
        logger.error('enum tag type must be an integer without refinement',
                     node=node, exc_type=TypeError)
    base_tag = get_base_type(tag_type)
    width = base_tag._bit_width
    lower = -(1 << (width - 1)) if base_tag._is_signed else 0
    upper = (1 << (width - int(base_tag._is_signed))) - 1
    variants = [(name, None if payload is void else payload, tag)
                for name, payload, tag in variants]
    validate_member_names([name for name, _, _ in variants], 'enum', node=node)
    seen_tags = {}
    for name, payload, tag in variants:
        if type(tag) is not int or not lower <= tag <= upper:
            logger.error(f'enum tag {tag!r} is not representable by {tag_type.get_name()}',
                         node=node, exc_type=TypeError)
        if tag in seen_tags and (payload is not None or seen_tags[tag] is not None):
            logger.error('enum payload variants require distinct tag values',
                         node=node, exc_type=TypeError)
        seen_tags[tag] = payload
        if payload is not None:
            validate_type_argument(payload, 'enum payload', node=node)

    # Build union for payloads (use variant names as field names)
    payload_items = []
    for var_name, ptype, _tag in variants:
        if ptype is not None:
            payload_items.append((var_name, ptype))
        else:
            payload_items.append((var_name, void))

    # Create union with all payload types using variant names as field names
    union_payload = union_type.handle_type_subscript(tuple(payload_items), node=node)

    # Build tag constants dict and collect valid tags
    tag_values = {}
    valid_tag_set = set()
    for var_name, _ptype, tag in variants:
        tag_values[var_name] = tag
        valid_tag_set.add(tag)

    # Create enum class name
    if class_name is None:
        class_name = f"enum[{', '.join(name for name, _, _ in variants)}]"

    # Create new enum class that inherits from EnumType
    enum_cls = type(
        class_name,
        (EnumType,),
        {
            '_pc_specialized': True,
            '_tag_type': tag_type,
            '_union_payload': union_payload,
            '_variant_names': [name for name, _, _ in variants],
            '_variant_types': [ptype for _, ptype, _ in variants],
            '_tag_values': tag_values,
            # Store valid tag values for discriminant type semantics
            '_valid_tag_values': valid_tag_set,
            '_discriminant_type': tag_type,  # The underlying integer type
        }
    )

    # Setup field types for CompositeType base class
    enum_cls._setup_field_types()

    # Set tag constants as class attributes
    for var_name, tag in tag_values.items():
        setattr(enum_cls, var_name, tag)

    return enum_cls


# Note: enum decorator is defined as a class at the bottom of this file
# (see: class enum(metaclass=enum_meta))
# This allows it to support both decorator syntax and subscript syntax



class EnumType(CompositeType):
    """Base class for enum types created via subscript or decorator

    This is the type returned by enum[...] subscript syntax.

    Enum is represented as a composite type with 2 fields:
    - Field 0: tag (integer discriminant)
    - Field 1: payload (union of variant types)

    Additional enum-specific attributes:
    - _tag_type: Type of the tag field
    - _variant_names: List of variant names
    - _variant_types: List of variant payload types
    - _tag_values: Dict[str, int] mapping variant names to tag values
    - _union_payload: Union type for all variant payloads

    Discriminant type semantics:
    - _valid_tag_values: Set of valid discriminant values
    - _discriminant_type: The underlying integer type for discriminants

    Conceptually, the discriminant type is:
        refined[_discriminant_type, is_valid_discriminant, "EnumDiscriminant"]

    This means:
    - Tag constants (Enum.Variant) are conceptually refined discriminant values
    - e[0] extracts the discriminant (tag field)
    - Comparisons e[0] == Enum.Variant compare discriminants
    - Comparing e == Enum.Variant is an error (struct vs int)
    """
    _is_enum = True
    _tag_type = None
    _variant_names = None
    _variant_types = None
    _tag_values = None
    _union_payload = None
    # Discriminant type attributes
    _valid_tag_values = None
    _discriminant_type = None
    
    @classmethod
    def map_type_components(cls, mapper):
        if getattr(cls, '_python_class', None) is not None or cls._variant_types is None:
            return cls
        payloads = [mapper(payload) for payload in cls._variant_types]
        tag_type = mapper(cls._tag_type)
        if tag_type is cls._tag_type and all(
                a is b for a, b in zip(payloads, cls._variant_types)):
            return cls
        variants = [(name, payload, cls._tag_values[name])
                    for name, payload in zip(cls._variant_names, payloads)]
        return _create_enum_type(variants, tag_type, node=None, class_name=cls.__name__)

    @classmethod
    def is_enum_type(cls) -> bool:
        """Override base class to return True for enum types."""
        return True

    @classmethod
    def _has_payload(cls):
        return any(item not in (None, void) for item in cls._variant_types)

    @classmethod
    def get_variants(cls):
        """Return declaration-order (name, payload type, tag) metadata."""
        return tuple((name, payload, cls._tag_values[name])
                     for name, payload in zip(cls._variant_names, cls._variant_types))
    
    @classmethod
    def get_ctypes_type(cls):
        """Get ctypes type for enum (struct with tag + union payload).
        
        Returns a ctypes.Structure with tag field and payload byte array.
        """
        import ctypes
        
        if cls._tag_type is None or cls._union_payload is None:
            return ctypes.c_void_p
        
        # Get tag ctypes type
        if hasattr(cls._tag_type, 'get_ctypes_type'):
            tag_ctype = cls._tag_type.get_ctypes_type()
        else:
            tag_ctype = ctypes.c_int32
        
        # Get payload ctypes type (union as byte array)
        if hasattr(cls._union_payload, 'get_ctypes_type'):
            payload_ctype = cls._union_payload.get_ctypes_type()
        else:
            payload_ctype = ctypes.c_uint8 * 8  # default
        
        # Create struct with tag + payload
        class_name = f"CEnum_{cls.get_name()}"
        fields = [('tag', tag_ctype)]
        if payload_ctype is not None:
            fields.append(('payload', payload_ctype))
        
        ctype = type(class_name, (ctypes.Structure,), {'_fields_': fields})
        from ..target_layout import validate_ctypes_layout
        return validate_ctypes_layout(
            cls, ctype, cls._layout_diagnostic_node(sys._getframe(1)),
            tuple(enumerate(name for name, _ in fields)))
    
    @classmethod
    def get_name(cls) -> str:
        if hasattr(cls, '__name__'):
            return cls.__name__
        return 'enum'
    
    @classmethod
    def get_llvm_type(cls, module_context):
        """Get LLVM type for enum: struct { tag, union_payload }
        
        Enum is a composite type with exactly 2 fields:
        - Field 0: tag (discriminant)
        - Field 1: payload (union)
        """
        from llvmlite import ir
        
        if cls._tag_type is None or cls._union_payload is None:
            logger.error(f"{cls.get_name()} requires tag type and union payload", node=None, exc_type=TypeError)
        
        tag_llvm = cls._tag_type.get_llvm_type(module_context)
        payload_llvm = cls._union_payload.get_llvm_type(module_context)
        return ir.LiteralStructType([tag_llvm, payload_llvm])
    
    @classmethod
    def get_layout(cls):
        if cls._tag_type is None or cls._union_payload is None:
            from ..target_layout import TypeLayout
            return TypeLayout.empty()

        from ..target_layout import get_target_layout, get_type_layout
        return get_target_layout().struct([
            get_type_layout(cls._tag_type),
            get_type_layout(cls._union_payload),
        ])

    @classmethod
    def get_size_bytes(cls) -> int:
        return cls.get_layout().allocation_size

    @classmethod
    def get_alignment(cls) -> int:
        return cls.get_layout().alignment

    @classmethod
    def _setup_field_types(cls):
        """Setup _field_types and _field_names for CompositeType base class
        
        Enum has exactly 2 fields: [tag, payload]
        This allows us to reuse CompositeType's subscript logic.
        """
        if cls._tag_type is None or cls._union_payload is None:
            return
        
        cls._field_types = [cls._tag_type, cls._union_payload]
        cls._field_names = ['tag', 'payload']
        cls._field_types_resolved = True
    
    @classmethod
    def handle_type_call(cls, visitor, func_ref, args, node):
        """Handle enum construction: E(E.Tag, payload) or E(E.Tag)
        
        Args:
            visitor: AST visitor
            func_ref: ValueRef of the callable (the enum type itself)
            args: [tag_value] or [tag_value, payload_value]
            node: ast.Call node
        """
        from ..valueref import wrap_value, ensure_ir
        from ..type_descriptor import (enum_constructor_error, enum_constructor_payload,
                                       enum_runtime_variants, _constant_value)
        from .types import void
        from llvmlite import ir

        admitted, payload_type = enum_constructor_payload(cls, args)
        known_tag, _ = _constant_value(args[0]) if args else (False, None)
        runtime_variants = (() if known_tag or admitted else
                            enum_runtime_variants(cls, args))
        if not admitted and not runtime_variants:
            logger.error(enum_constructor_error(cls, args), node=node, exc_type=TypeError)
        tag_value = visitor.implicit_coercer.coerce(args[0], cls._tag_type, node)
        enum_llvm = cls.get_llvm_type(visitor.module.context)
        allocation = visitor.builder.alloca(enum_llvm, name="enum.value")
        visitor.builder.store(ir.Constant(enum_llvm, None), allocation)
        zero = ir.Constant(ir.IntType(32), 0)
        tag_pointer = visitor.builder.gep(allocation, [zero, zero], inbounds=True)
        visitor.builder.store(ensure_ir(tag_value), tag_pointer)
        def store_payload(payload_type):
            if payload_type in (None, void):
                return
            payload = visitor.implicit_coercer.coerce(args[1], payload_type, node)
            payload_pointer = visitor.builder.gep(
                allocation, [zero, ir.Constant(ir.IntType(32), 1)], inbounds=True)
            payload_pointer = visitor.builder.bitcast(
                payload_pointer,
                ir.PointerType(payload_type.get_llvm_type(visitor.module.context)))
            visitor.builder.store(ensure_ir(payload), payload_pointer)

        if runtime_variants:
            merge = visitor.builder.create_block('enum.constructed')
            invalid = visitor.builder.create_block('enum.invalid_tag')
            switch = visitor.builder.switch(ensure_ir(tag_value), invalid)
            for tag, variant_type in runtime_variants:
                branch = visitor.builder.create_block('enum.variant')
                switch.add_case(ir.Constant(ensure_ir(tag_value).type, tag), branch)
                visitor.builder.position_at_end(branch)
                store_payload(variant_type)
                visitor.builder.branch(merge)
            visitor.builder.position_at_end(invalid)
            visitor.builder.trap()
            visitor.builder.position_at_end(merge)
        else:
            store_payload(payload_type)
        result = visitor.builder.load(allocation)
        return wrap_value(result, kind="address", type_hint=cls, address=allocation)

    @classmethod
    def handle_attribute(cls, visitor, base, attr_name, node):
        """Handle attribute access on enum type (for constants like EnumType.VARIANT)

        Args:
            visitor: AST visitor
            base: Pre-evaluated base (should be the enum class itself)
            attr_name: Attribute name (variant name)
            node: ast.Attribute node

        Returns:
            ValueRef with tag constant value (as Python constant for consistency)

        Tag constants are conceptually discriminant values.
        - Enum.Variant returns a pyconst[N] where N is the tag value
        - This can be used in discriminant comparisons: e[0] == Enum.Variant
        - The pyconst carries metadata indicating it's a valid discriminant

        The value is compile-time known and can only be promoted to the
        enum's discriminant type (tag_type), not to arbitrary integers.
        """
        from ..valueref import wrap_value
        from ..builtin_entities.python_type import PythonType

        # Check if this is a variant name
        if hasattr(cls, attr_name):
            tag_value = getattr(cls, attr_name)
            if isinstance(tag_value, int):
                # Return tag as Python constant (follows PC convention)
                # Mark this as a discriminant constant by storing enum info
                python_type_inst = PythonType.wrap(tag_value, is_constant=True)
                # Store discriminant metadata for type checking
                python_type_inst._is_discriminant = True
                python_type_inst._enum_type = cls
                python_type_inst._variant_name = attr_name
                return wrap_value(tag_value, kind="python", type_hint=python_type_inst)

        # Fall back to class-level method lookup (compiled wrappers attached
        # by @enum/class-method support).
        from ..decorators.class_methods import (
            lookup_class_method, wrap_class_method_as_python_value,
        )
        method = lookup_class_method(cls, attr_name)
        if method is not None:
            return wrap_class_method_as_python_value(method, node)

        logger.error(f"Enum type {cls.get_name()} has no attribute '{attr_name}'",
                    node=node, exc_type=AttributeError)
    
    @classmethod
    def _project_field(cls, visitor, base, index, node):
        from llvmlite import ir
        from ..ir_helpers import propagate_qualifiers

        field_type = cls._get_field_type(index, node)
        address = cls._get_value_address(visitor, base)
        indices = [ir.Constant(ir.IntType(32), i) for i in (0, index)]
        field = visitor.builder.gep(address, indices, inbounds=True)
        result = wrap_value(field, kind='address', address=field,
                            type_hint=propagate_qualifiers(base.type_hint, field_type))
        if cls._has_payload():
            result.enum_field = cls._field_names[index]
        return result

    @classmethod
    def _project_variant(cls, visitor, base, variant_index, node):
        """Project the payload selected by a constructor pattern."""
        from ..literal_protocol import project_subscript

        payload = cls._project_field(visitor, base, 1, node)
        return project_subscript(visitor, payload, variant_index, node)

    @classmethod
    def handle_subscript(cls, visitor, base, index, node):
        """Handle enum[...] type subscript or value subscript
        
        Two modes:
        1. Type subscript (index=None): Create new enum type from variants
           Example: enum[A, B: i32]
        
        2. Value subscript (index!=None): Access enum fields by index
           Example: enum_val[0] -> tag, enum_val[1] -> payload
        """
        import ast
        from ..valueref import wrap_value
        
        if index is not None:
            index_val = extract_constant_index(index, node, "enum subscript")
            return cls._project_field(visitor, base, index_val, node)

        # Type subscript: enum[Variant1, Variant2: Type2, ...]
        if index is None:
            slice_node = node.slice
            
            # Parse variants - enum has different syntax than struct/union
            # Handle single item (not a tuple)
            if not isinstance(slice_node, ast.Tuple):
                items = [slice_node]
            else:
                items = slice_node.elts
            
            # Parse each variant
            variants = []  # List of (name, type)
            for item in items:
                if isinstance(item, ast.Name):
                    # Bare name - no payload (void)
                    var_name = item.id
                    var_type = void
                    variants.append((var_name, var_type))
                elif isinstance(item, ast.Slice):
                    # Name: Type syntax
                    # lower = variant name, upper = payload type
                    if isinstance(item.lower, ast.Name):
                        var_name = item.lower.id
                    elif isinstance(item.lower, ast.Constant) and isinstance(item.lower.value, str):
                        var_name = item.lower.value
                    else:
                        logger.error(f"Enum variant name must be an identifier or string, got {ast.dump(item.lower)}",
                                    node=node, exc_type=TypeError)
                    
                    # Parse payload type
                    var_type = visitor.type_resolver.resolve_annotation(item.upper, item.upper)
                    variants.append((var_name, var_type))
                else:
                    logger.error(f"Invalid enum variant syntax: {ast.dump(item)}",
                                node=node, exc_type=TypeError)
            
            # Assign auto tags and build variant list for factory
            resolved_variants = []
            next_tag = 0
            for var_name, var_type in variants:
                resolved_variants.append((var_name, var_type, next_tag))
                next_tag += 1
            
            # Use unified factory to create enum type
            enum_cls = _create_enum_type(resolved_variants, i8, node=node)
            
            # Return as ValueRef with type as value (for callable protocol)
            return wrap_value(enum_cls, kind="python", type_hint=enum_cls)
        else:
            # Value subscript: should not happen on enum types
            logger.error("Enum types do not support value subscripting", node=node, exc_type=TypeError)
    
    @classmethod
    def handle_type_subscript(cls, items, node):
        """Handle type subscript with normalized items (for type resolver)
        
        Items are normalized to Tuple[Tuple[Optional[str], type], ...].
        """
        import builtins
        
        if not isinstance(items, builtins.tuple):
            items = (items,)
        
        if len(items) == 0:
            logger.error("enum requires at least one variant", node=node, exc_type=TypeError)
        
        # Parse variants
        variants = []
        for name, var_type in items:
            if name is None:
                logger.error(f"Enum variants must have names, got unnamed type {var_type}",
                            node=node, exc_type=TypeError)
            variants.append((name, var_type))
        
        # Assign auto tags and build variant list for factory
        resolved_variants = []
        next_tag = 0
        for var_name, var_type in variants:
            resolved_variants.append((var_name, var_type, next_tag))
            next_tag += 1
        
        # Use unified factory to create enum type
        return _create_enum_type(resolved_variants, i8, node=node)
    
    @classmethod
    def __class_getitem__(cls, item):
        """Python runtime entry point using normalization -> handle_type_subscript"""
        normalized = cls.normalize_subscript_items(item, node=None)
        return cls.handle_type_subscript(normalized, node=None)


# Make enum support subscript syntax
class enum_meta(type):
    """Metaclass to enable enum[...] subscript syntax"""
    
    def __getitem__(cls, item):
        """Handle enum[Variant1: Type1, Variant2: Type2, ...] syntax
        
        Creates an anonymous enum type with default tag type (i8).
        """
        import builtins
        node = logger.current_location() or SourceLocation.from_frame(sys._getframe(1))
        
        # Parse subscript items
        if not isinstance(item, builtins.tuple):
            items = (item,)
        else:
            items = item
        
        # Parse variants
        variants = []  # List of (name, type_or_None, tag)
        next_tag = 0
        for it in items:
            if isinstance(it, str):
                # Plain name - no payload (void)
                variants.append((it, None, next_tag))
                next_tag += 1
            elif isinstance(it, builtins.slice):
                # Name: Type syntax comes as a slice
                if it.step is not None:
                    logger.error(f"Invalid enum variant syntax: {it}", node=node, exc_type=TypeError)
                
                # Get variant name
                if isinstance(it.start, str):
                    var_name = it.start
                else:
                    var_name = str(it.start)
                
                # Get variant type (None means no payload)
                var_type = it.stop
                variants.append((var_name, var_type, next_tag))
                next_tag += 1
            else:
                # Unknown format
                logger.error(f"Invalid enum variant: {it}", node=node, exc_type=TypeError)
        
        # Use unified factory to create enum type
        return _create_enum_type(variants, i8, node=node)


# Replace the enum function with a class that has the metaclass
class enum(metaclass=enum_meta):
    """Enum type factory - supports decorator and subscript syntax
    
    Decorator usage (accepts explicit tag width and optional parameters):
        @enum           # default i8
        @enum(i32)      # explicit tag width
        @enum(i32, suffix=my_type)  # with suffix for generic instantiation
        @enum(i32, anonymous=True)  # with anonymous naming
        class MyEnum:
            Variant1: i32
            Variant2: None
    
    Subscript usage (uses default tag width i8):
        E = enum[Variant1: i32, Variant2: None]
    """

    @staticmethod
    def tag_type(enum_type):
        """Return the integer type used to store an enum's discriminant."""
        if (not isinstance(enum_type, type) or not issubclass(enum_type, EnumType)
                or enum_type._tag_type is None):
            logger.error('enum.tag_type expects a defined enum type',
                         node=logger.current_location(), exc_type=TypeError)
        return enum_type._tag_type
    
    @classmethod
    def handle_subscript(cls, visitor, base, index, node):
        """Handle enum[...] type subscript in PC code
        
        Delegates to EnumType.handle_subscript for implementation.
        """
        return EnumType.handle_subscript(visitor, base, index, node)
    
    def __init__(self, tag_type_or_class=None, suffix=None, anonymous=False):
        """Initialize with tag type for decorator usage or class for direct decoration"""
        # Handle @enum without parens: __init__ not called, __call__ gets the class directly
        # Handle @enum(i32): __init__ gets i32, __call__ gets the class
        # Handle @enum(i32, suffix=t): __init__ gets i32 and suffix
        # Handle @enum: __init__ gets None (default), __call__ gets the class
        
        self.suffix = suffix
        self.anonymous = anonymous
        
        if tag_type_or_class is None:
            # @enum() or used in enum[...] (won't reach here for subscript)
            self.tag_type = i8
        elif isinstance(tag_type_or_class, type) and not hasattr(tag_type_or_class, 'get_llvm_type'):
            # @enum without parens - got the class directly
            # This shouldn't happen with proper metaclass, but handle it anyway
            self.tag_type = i8
            self._cls = tag_type_or_class
        else:
            # @enum(i32) or @enum(i32, suffix=...) - got a tag type
            self.tag_type = tag_type_or_class
    
    def __call__(self, cls):
        """Decorator application"""
        return _create_enum_class(cls, self.tag_type, self.suffix, self.anonymous)
    
    def __new__(cls, tag_type_or_class=None, suffix=None, anonymous=False):
        """Handle @enum without parens and with parameters"""
        # If called with a class as the only argument, it's direct decoration
        if (tag_type_or_class is not None and 
            isinstance(tag_type_or_class, type) and 
            not hasattr(tag_type_or_class, 'get_llvm_type')):
            # @enum without parens - directly decorate
            return _create_enum_class(tag_type_or_class, i8, suffix, anonymous)
        
        # Otherwise, create instance for later __call__
        instance = object.__new__(cls)
        return instance


def _create_enum_class(cls, tag_type, suffix=None, anonymous=False):
    """Build enum class from type annotations
    
    Parses __annotations__ dict for variant definitions with syntax:
    - VarName: Type = explicit_tag
    - VarName: Type (auto tag)
    - VarName (no payload, auto tag)
    
    Args:
        cls: The class definition to convert to enum
        tag_type: Type for the tag field (e.g., i8, i32)
        suffix: Optional specialization for the declaration and its methods
        anonymous: Optional anonymous naming flag (currently unused for enums)
    """
    from ..type_resolver import TypeResolver
    from ..registry import get_unified_registry
    from ..decorators.visible import capture_user_caller_symbols

    # Capture user-frame symbols before walking pythoc-internal frames so the
    # enum body's plain-def methods can resolve factory closures.
    captured_symbols = capture_user_caller_symbols()

    # Get user globals from the class's module
    import sys
    module_name = cls.__module__
    user_globals = {}
    if module_name in sys.modules:
        user_globals = vars(sys.modules[module_name])

    from ..decorators.annotation_resolver import build_annotation_namespace
    namespace = build_annotation_namespace(
        user_globals, is_dynamic='.<locals>.' in cls.__qualname__, definition=cls)
    namespace.pop(cls.__name__, None)
    namespace.type_owner_name = cls.__name__
    namespace.type_owner_namespace = cls.__dict__
    type_resolver = TypeResolver(user_globals=namespace)
    
    variants = []
    from ..decorators.class_methods import _read_class_source, attach_class_methods
    class_ast, source = _read_class_source(cls)
    annotations = getattr(cls, '__annotations__', {})
    for name, annotation, tag, node in _enum_declarations(cls, annotations, class_ast):
        with logger.at_node(node, source=source):
            payload = (None if annotation is None or annotation == 'None' else
                       type_resolver.resolve_annotation(annotation, node, defer_unresolved=True))
        variants.append((name, payload, tag))
    
    # Assign auto tags
    next_tag = 0
    resolved_variants: List[Tuple[str, Optional[Any], int]] = []
    for var_name, payload_type, explicit_tag in variants:
        if explicit_tag is not None:
            tag = explicit_tag
            next_tag = tag + 1
        else:
            tag = next_tag
            next_tag += 1
        resolved_variants.append((var_name, payload_type, tag))
    
    # Use unified factory to create enum type
    with logger.at_node(class_ast, source=source):
        enum_cls = _create_enum_type(resolved_variants, tag_type, node=class_ast,
                                     class_name=cls.__name__)

    # The decorator replaces the original class. Bind self references to the
    # resulting enum, using the same rule as struct and union declarations.
    namespace[cls.__name__] = enum_cls
    enum_cls._variant_types[:] = [TypeResolver.bind_type_references(
        payload, namespace, self_types={cls.__name__: enum_cls})
        for payload in enum_cls._variant_types]
    enum_cls._union_payload._field_types[:] = [
        void if payload is None else payload for payload in enum_cls._variant_types]
    
    # Keep declaration metadata on the replacement class. Copy the descriptor
    # so a classmethod projection receives the decorated enum as its owner.
    from ..utils.naming import normalize_suffix
    enum_cls.__module__ = cls.__module__
    enum_cls.__qualname__ = cls.__qualname__
    enum_cls._python_class = cls
    enum_cls._compile_suffix = normalize_suffix(suffix)
    if '__pc_autosuffix__' in vars(cls):
        enum_cls.__pc_autosuffix__ = vars(cls)['__pc_autosuffix__']
    
    # Inject Python-level constructor that returns pc_literal
    from .composite_base import _inject_pc_literal_constructor
    _inject_pc_literal_constructor(enum_cls, enum_cls)

    # Register in forward reference system so other types can reference this enum
    from ..forward_ref import mark_type_defined
    mark_type_defined(cls.__name__, enum_cls)
    
    # handle_attribute is inherited from EnumType base class (no need to override)

    # Compile and attach plain-def methods declared in the enum body. Source
    # is taken from the original `cls`; wrappers are attached on `enum_cls`.
    attach_class_methods(
        enum_cls,
        source_cls=cls,
        class_compile_suffix=enum_cls._compile_suffix,
        captured_symbols=captured_symbols,
        class_body=class_ast.body if class_ast is not None else [],
    )

    return enum_cls
