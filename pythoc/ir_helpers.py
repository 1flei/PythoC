"""IR generation helpers for type qualifiers (const, volatile)"""
import copy
from dataclasses import dataclass
import json
from llvmlite import binding, ir
from typing import Any, Optional
from .logger import logger
from .type_descriptor import strip_qualifiers


def alloca_in_entry(builder, llvm_type, name=""):
    """Allocate a fixed compiler scratch slot once per function invocation."""
    if not isinstance(builder, ir.IRBuilder):
        return builder.alloca_in_entry(llvm_type, name)
    with builder.goto_entry_block():
        return builder.alloca(llvm_type, name=name)


def propagate_qualifiers(from_type: Any, to_type: Any) -> Any:
    """Propagate qualifiers from one type to another
    
    When accessing a member of a const/volatile object, the member should
    also be const/volatile.
    
    Args:
        from_type: Source type (may have qualifiers)
        to_type: Target type (base type without qualifiers)
    
    Returns:
        Target type with qualifiers from source type applied
    
    Example:
        propagate_qualifiers(const[array[i32, 5]], i32) -> const[i32]
        propagate_qualifiers(volatile[ptr[i32]], i32) -> volatile[i32]
        propagate_qualifiers(const[volatile[struct]], field_type) -> const[volatile[field_type]]
    """
    if from_type is None or to_type is None:
        return to_type
    
    from .builtin_entities.qualifiers import const, volatile
    from .type_descriptor import _flags
    flags = _flags(from_type)
    from .type_converter import get_base_type
    source = strip_qualifiers(from_type)
    base = get_base_type(source)
    if (getattr(source, '_is_refined', False)
            and (getattr(base, '_field_types', None) is not None
                 or getattr(base, 'dimensions', None) is not None)):
        # Mutating a subobject cannot establish the predicate on its owner.
        # A copy with its proof erased can still be modified and re-proved.
        flags = dict(flags, const=True)
    result = const[to_type] if flags.get('const') else to_type
    return volatile[result] if flags.get('volatile') else result


def is_qualifier_type(pc_type: Any, qualifier_name: str) -> bool:
    """Check if a PC type has a specific qualifier"""
    if pc_type is None:
        return False
    
    # Check if type has get_qualifier_flags method
    if hasattr(pc_type, 'get_qualifier_flags'):
        flags = pc_type.get_qualifier_flags()
        return flags.get(qualifier_name, False)
    
    # Check for is_* methods as fallback
    check_method = f'is_{qualifier_name}'
    if hasattr(pc_type, check_method):
        method = getattr(pc_type, check_method)
        if callable(method):
            try:
                return method()
            except:
                pass
    
    return False


def is_const(pc_type: Any) -> bool:
    """Check if type is const qualified"""
    return is_qualifier_type(pc_type, 'const')


def is_volatile(pc_type: Any) -> bool:
    """Check if type is volatile qualified"""
    return is_qualifier_type(pc_type, 'volatile')


def is_static(pc_type: Any) -> bool:
    """Check if type is static qualified"""
    return is_qualifier_type(pc_type, 'static')


def is_thread_local(pc_type: Any) -> bool:
    """Check if type is thread_local qualified"""
    return is_qualifier_type(pc_type, 'thread_local')


def initialize_static_global(storage, pc_type, initializer):
    """Install a static initializer and its storage qualifiers."""
    from .type_descriptor import _contains_storage

    storage.initializer = initializer
    storage.global_constant = (
        storage.linkage != 'common' and is_const(pc_type)
        and not _contains_storage(pc_type, is_volatile)
    )


def is_link_time_constant(value: Any) -> bool:
    """Check if an IR value is usable inside a constant (static) initializer.

    ir.Constant covers folded constants. ir.GlobalValue subclasses
    (ir.Function, ir.GlobalVariable) are link-time constants and valid
    elements of constant aggregate initializers, even though llvmlite does
    not model them as ir.Constant.
    """
    return isinstance(value, (ir.Constant, ir.GlobalValue))


# Linkage kinds supported by @compile(linkage=...). They map to the C
# toolchain concepts of a plain external definition (default), a static
# function (internal), and inline/ODR definitions (weak_odr / linkonce_odr).
FUNC_LINKAGE_KINDS = frozenset({'external', 'internal', 'weak', 'weak_odr', 'linkonce_odr'})


def validate_func_linkage(linkage: Optional[str], node,
                          func_name: Optional[str] = None) -> Optional[str]:
    """Validate a user-requested function linkage kind.

    Returns the normalized linkage: None for the default external linkage,
    so not specifying linkage keeps the emitted IR byte-identical to before.
    Unsupported values raise a loud error.
    """
    if linkage is None:
        return None
    if linkage not in FUNC_LINKAGE_KINDS:
        logger.error(
            f"Unsupported linkage '{linkage}'"
            + (f" for function '{func_name}'" if func_name else "")
            + f"; expected one of {sorted(FUNC_LINKAGE_KINDS)}",
            node=node, exc_type=TypeError)
    return None if linkage == 'external' else linkage


def validate_symbol_visibility(visibility: Optional[str], node=None) -> Optional[str]:
    """Validate native symbol visibility independently of linkage strength."""
    if visibility is None or visibility == 'default':
        return None
    if visibility not in ('hidden', 'protected'):
        logger.error(f"Unsupported symbol visibility '{visibility}'",
                     node=node, exc_type=TypeError)
    return visibility


def llvm_symbol_prefix(linkage: Optional[str], visibility: Optional[str]) -> str:
    """Combine the prefix tokens emitted together by llvmlite."""
    if linkage == 'internal':
        return linkage
    return ' '.join(token for token in (linkage, visibility) if token)


class NativeGlobalVariable(ir.GlobalVariable):
    """Render data visibility separately from llvmlite's linkage field."""

    visibility = None

    @property
    def uses_coff_comdat(self):
        return (self.initializer is not None
                and self.linkage in ('weak_odr', 'linkonce_odr')
                and binding.get_triple_parts(self.parent.triple).ObjectFormat == 'COFF')

    def descr(self, buf):
        from .config import config

        local = config._relocation_model == 'static' and self.linkage != 'extern_weak'
        parts = []
        super().descr(parts)
        if self.linkage not in ('internal', 'private'):
            # Emit visibility separately so llvm receives a declaration.
            index = int(bool(self.linkage) or self.initializer is None)
            if self.visibility:
                parts.insert(index, self.visibility + ' ')
            if local:
                parts.insert(index, 'dso_local ')
        if self.uses_coff_comdat:
            parts.insert(-1, ', comdat')
        buf.extend(parts)


def merge_native_declaration(value, weak, visibility, attrs, node):
    """Require identical linkage metadata for declarations of one symbol."""
    contract = (weak, visibility, frozenset(attrs))
    previous = getattr(value, '_pc_declaration_contract', None)
    if previous is not None and previous != contract:
        logger.error(f'Conflicting linkage, visibility or attributes for native symbol {value.name!r}',
                     node=node, exc_type=TypeError)
    value._pc_declaration_contract = contract


def declare_native_global(module, llvm_type, symbol, tls, node, *, weak=False, visibility=None):
    """Get a compatible global object and report whether it was created."""
    value = module.globals.get(symbol)
    if value is not None:
        if (not isinstance(value, ir.GlobalVariable) or value.value_type != llvm_type
                or (value.storage_class == 'thread_local') != tls):
            logger.error(f'Incompatible declaration of global symbol {symbol!r}',
                         node=node, exc_type=TypeError)
        merge_native_declaration(value, weak, visibility, (), node)
        return value, False
    value = NativeGlobalVariable(module, llvm_type, symbol)
    merge_native_declaration(value, weak, visibility, (), node)
    value.linkage = 'extern_weak' if weak else 'external'
    value.visibility = visibility
    if tls:
        value.storage_class = 'thread_local'
    return value, True


def declare_typed_global(module, pc_type, symbol, tls, node, *, weak=False, visibility=None):
    """Reuse the storage layout of a repeated declaration with frozen bindings."""
    from .session import CompileSession

    graph = CompileSession.current().type_graph
    existing = module.globals.get(symbol)
    with graph._lock:
        revision = graph._revision()
        cache = getattr(existing, '_pc_typed_global', None)
        if cache is not None and cache[0] is pc_type and cache[1:] == (graph, revision):
            llvm_type = existing.value_type
        else:
            llvm_type = pc_type.get_llvm_type(module.context)
        value, created = declare_native_global(
            module, llvm_type, symbol, tls, node, weak=weak, visibility=visibility)
        if isinstance(pc_type, type) and (pc_type in graph.prepared_types
                or getattr(pc_type, '_struct_type', None) in graph.prepared_types):
            value._pc_typed_global = (pc_type, graph, graph._revision())
    return value, created


@dataclass(frozen=True)
class _NativeAlias:
    name: str
    target: ir.GlobalValue
    prefix: str
    storage: str
    value_type: ir.Type
    kind: str = "alias"

    def __str__(self):
        from llvmlite.ir.values import _escape_string

        qualifiers = ' '.join(part for part in (self.prefix, self.storage) if part)
        if qualifiers:
            qualifiers += ' '
        return (f'@"{_escape_string(self.name)}" = {qualifiers}{self.kind} {self.value_type}, '
                f'{self.target.type} {self.target.get_reference()}')


def define_native_alias(module, name, target_name, linkage, visibility, node,
                        *, indirect=False, used=False):
    target = module.globals.get(target_name)
    declaration = module.globals.get(name)
    if isinstance(target, ir.Function) and not target.is_declaration:
        value_type = target.function_type
        if indirect:
            if value_type.args or value_type.var_arg:
                logger.error('An indirect function resolver must take no arguments',
                             node=node, exc_type=TypeError)
            value_type = getattr(value_type.return_type, 'pointee', None)
            if not isinstance(value_type, ir.FunctionType):
                logger.error('An indirect function requires a resolver returning a typed function pointer',
                             node=node, exc_type=TypeError)
        storage = ''
        compatible = (isinstance(declaration, ir.Function)
                      and declaration.is_declaration
                      and declaration.function_type == value_type
                      and (indirect or getattr(declaration, '_pc_abi_attributes', ((), ()))
                           == getattr(target, '_pc_abi_attributes', ((), ())))
                      and (declaration.calling_convention or 'ccc')
                      == (target.calling_convention or 'ccc'))
    elif not indirect and isinstance(target, ir.GlobalVariable) and target.initializer is not None:
        if target.linkage == 'common':
            logger.error('A global alias requires a definition with allocated storage',
                         node=node, exc_type=ValueError)
        value_type = target.value_type
        storage = target.storage_class
        compatible = (isinstance(declaration, ir.GlobalVariable)
                      and declaration.initializer is None
                      and declaration.value_type == value_type
                      and declaration.storage_class == storage)
    else:
        logger.error(f'Global alias {name!r} requires a definition of {target_name!r}',
                     node=node, exc_type=ValueError)

    weak = linkage in ('weak', 'weak_odr', 'linkonce_odr')
    if declaration is not None:
        contract = getattr(declaration, '_pc_declaration_contract', None)
        if not compatible or (contract is not None and contract[:2] != (weak, visibility)):
            logger.error(f'Conflicting declaration or definition of global alias {name!r}',
                         node=node, exc_type=ValueError)

    if not hasattr(module, '_pc_native_aliases'):
        module._pc_native_aliases = {}
    prefix = llvm_symbol_prefix(linkage, visibility)
    kind = 'ifunc' if indirect else 'alias'
    module._pc_native_aliases[name] = _NativeAlias(name, target, prefix, storage, value_type, kind)
    if weak and binding.get_triple_parts(module.triple).ObjectFormat == 'MachO':
        _export_macho_weak_alias(module, name, node)
    if used:
        from llvmlite.ir.values import _escape_string

        pointer_type = ir.IntType(8).as_pointer()
        address = ir.FormattedConstant(
            pointer_type, f'bitcast ({value_type.as_pointer()} @"{_escape_string(name)}" to {pointer_type})',
        )
        _retain_native_address(module, address, 'llvm.used')


def _export_macho_weak_alias(module, name, node):
    from .config import config

    machine = binding.get_triple_parts(module.triple).Arch
    host = binding.get_triple_parts(binding.get_default_triple()).Arch
    if machine != host and config._object_emitter is None:
        logger.error('Cross-target weak Mach-O aliases require a target object emitter',
                     node=node, exc_type=ValueError)
    # LLVM's Mach-O alias lowering emits .weak_reference even for a definition.
    symbol = name[1:] if name.startswith('\x01') else '_' + name
    symbol = json.dumps(symbol, ensure_ascii=False)
    directive = f'.globl {symbol}\n.weak_definition {symbol}'
    module._pc_module_asm = (*getattr(module, '_pc_module_asm', ()), directive)


def render_native_module(module):
    aliases = getattr(module, '_pc_native_aliases', None)
    rendered = module
    if aliases:
        rendered = copy.copy(module)
        rendered.globals = module.globals.copy()
        rendered.globals.update(aliases)
    comdats = ''.join(
        f'${value.get_reference()[1:]} = comdat any\n'
        for value in rendered.globals.values()
        if isinstance(value, NativeGlobalVariable) and value.uses_coff_comdat
    )
    return str(rendered) + '\n' + comdats if comdats else str(rendered)


def set_native_definition_properties(value, alignment, section, used, target_features=''):
    from llvmlite.ir.values import _escape_string

    if isinstance(value, ir.Function):
        if alignment is not None or target_features:
            from .llvm_extensions import _NativeFunctionAttributes
            from .target_layout import target_machine_identity

            attributes = {}
            if target_features:
                attributes['target-features'] = ','.join(
                    filter(None, (target_machine_identity()[1], target_features)),
                )
            value.attributes = _NativeFunctionAttributes(
                value.attributes, attributes, alignment=alignment,
            )
    elif alignment is not None:
        value.align = alignment
    if section is not None:
        value.section = _escape_string(section)
    if used:
        retain_native_definition(value)


def retain_native_definition(value):
    byte_pointer = ir.IntType(8).as_pointer()
    _retain_native_address(value.parent, value.bitcast(byte_pointer), 'llvm.compiler.used')


def _retain_native_address(module, address, name):
    retained = module.globals.get(name)
    addresses = list(retained.initializer.constant) if retained is not None else []
    addresses.append(address)
    array_type = ir.ArrayType(address.type, len(addresses))
    if retained is None:
        retained = ir.GlobalVariable(module, array_type, name)
        retained.linkage = 'appending'
        retained.section = 'llvm.metadata'
    else:
        retained.type = array_type.as_pointer()
        retained.value_type = array_type
    retained.initializer = ir.Constant(array_type, addresses)


def define_storage_address(target, name):
    """Expose the live storage and its original initialized bytes."""
    from .config import config

    if not config._emit_storage_readers:
        return
    module = target.parent
    if name in module.globals:
        return
    initial = ir.GlobalVariable(module, target.value_type, name + '_initial')
    initial.linkage = 'private'
    initial.global_constant = True
    initial.unnamed_addr = True
    initial.initializer = target.initializer
    address_type = ir.IntType(8).as_pointer()
    function = ir.Function(module, ir.FunctionType(address_type, (ir.IntType(8),)), name)
    function.linkage = 'weak_odr'
    builder = ir.IRBuilder(function.append_basic_block('entry'))
    use_initial = builder.icmp_unsigned('!=', function.args[0], ir.Constant(ir.IntType(8), 0))
    builder.ret(builder.select(use_initial, builder.bitcast(initial, address_type),
                               builder.bitcast(target, address_type)))
    readers = getattr(module, '_pc_storage_readers', None)
    if readers is None:
        module._pc_storage_readers = readers = set()
    readers.add(name)


def make_memory_volatile(instruction):
    """Preserve the complete LLVM memory descriptor while marking volatility."""
    if not isinstance(instruction, ir.Instruction) or getattr(instruction, '_is_volatile', False):
        return instruction
    marker = instruction.opname + ' '
    original = instruction.descr

    def volatile_descr(buffer):
        pieces = []
        original(pieces)
        buffer.append(''.join(pieces).replace(marker, marker + 'volatile ', 1))

    instruction.descr = volatile_descr
    instruction._is_volatile = True
    return instruction


def make_load_volatile(load_inst):
    return make_memory_volatile(load_inst)


def make_store_volatile(store_inst):
    return make_memory_volatile(store_inst)


def safe_load(builder: ir.IRBuilder, ptr: ir.Value, pc_type: Any = None, 
              name: str = '', align: Any = None) -> ir.LoadInstr:
    """Load with automatic volatile handling based on type qualifiers
    
    Args:
        builder: LLVM IR builder
        ptr: Pointer to load from
        pc_type: PC type hint (will check for volatile qualifier)
        name: Optional name for the loaded value
        align: Optional alignment
    
    Returns:
        Load instruction (volatile if type is volatile-qualified)
    """
    if is_volatile(pc_type):
        volatile_load = getattr(builder, 'load_volatile', None)
        if volatile_load is not None:
            return volatile_load(ptr, name=name, align=align)
    load_inst = builder.load(ptr, name=name, align=align)
    
    # Check if type is volatile
    if is_volatile(pc_type):
        make_load_volatile(load_inst)
    
    return load_inst


def check_const_store(pc_type, node=None):
    """Apply the common const-mutation check before emitting a store."""
    from .type_descriptor import contains_const_storage
    if contains_const_storage(pc_type):
        type_name = pc_type.get_name() if hasattr(pc_type, 'get_name') else str(pc_type)
        logger.error(f"Cannot reassign to const variable of type {type_name}", node=node)


def safe_store(builder: ir.IRBuilder, value: ir.Value, ptr: ir.Value,
               pc_type: Any = None, align: Any = None, node: Any = None) -> ir.StoreInstr:
    """Store with automatic volatile handling and const checking
    
    Args:
        builder: LLVM IR builder
        value: Value to store
        ptr: Pointer to store to
        pc_type: PC type hint (will check for const/volatile qualifiers)
        align: Optional alignment
        node: AST node for error reporting
    
    Returns:
        Store instruction (volatile if type is volatile-qualified)
    
    Raises:
        RuntimeError: If attempting to modify const-qualified type
    """
    check_const_store(pc_type, node)
    return initialize_storage(builder, value, ptr, pc_type, align=align)


def initialize_storage(builder, value, ptr, pc_type, align=None):
    """Write an initial value, including the observable store to volatile storage."""
    if is_volatile(pc_type):
        volatile_store = getattr(builder, 'store_volatile', None)
        if volatile_store is not None:
            return volatile_store(value, ptr, align=align)
        return make_store_volatile(builder.store(value, ptr, align=align))
    return builder.store(value, ptr, align=align)
