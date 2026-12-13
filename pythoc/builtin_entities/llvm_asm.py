"""
llvm_asm: Direct LLVM inline assembly emission from PythoC.

A compiler intrinsic (BuiltinFunction) that emits inline assembly directly
into the LLVM IR output.  This is PythoC's "escape hatch" for platform-specific
instructions that cannot be expressed in the normal type system.

Usage:

    from pythoc.ops import llvm_asm

    # Simple side-effect (no inputs/outputs):
    @compile
    def spin_hint() -> void:
        llvm_asm("pause", "~{memory}")

    # With input operands:
    @compile
    def memory_fence_store(addr: ptr[i32], val: i32) -> void:
        llvm_asm("movl $1, ($0)", "r,r,~{memory}", inputs=[addr, val])

    # With output (returns a value):
    @compile
    def read_cycle_counter() -> u64:
        return llvm_asm("rdtsc; shl $$32, %rdx; or %rdx, %rax",
                        "=A,~{rdx}", ret_type=u64)

Forms:
    llvm_asm(asm_str, constraints)                          -> void
    llvm_asm(asm_str, constraints, side_effect=False)       -> void
    llvm_asm(asm_str, constraints, inputs=[...])            -> void
    llvm_asm(asm_str, constraints, ret_type=T, inputs=[...]) -> T
    llvm_asm(asm_str, constraints, T, *operands)            -> T

All string/type arguments must be compile-time constants.
"~{memory}" is an LLVM memory clobber: the asm may read and write any
memory.  It is not a prefetch hint.
"""
import ast

from .base import BuiltinFunction
from ..llvm_extensions import CALLBR_OUTPUTS_ON_TAKEN_EDGES
from ..valueref import ensure_ir, wrap_python_constant, wrap_value
from ..logger import logger


class llvm_asm(BuiltinFunction):
    """llvm_asm(asm_str, constraints, ...) -> void | T

    Emit inline assembly directly into the LLVM IR output.
    """

    _pc_call_keywords = ('side_effect', 'ret_type', 'inputs')

    @classmethod
    def get_name(cls) -> str:
        return 'llvm_asm'

    @classmethod
    def handle_type_call(cls, visitor, func_ref, args, node: ast.Call):
        """Emit inline asm IR.

        Positional args:
            args[0]: assembly string
            args[1]: constraint string
            args[2:]: optional side_effect bool, optional ret type, then operands

        Keyword args:
            side_effect: bool = True
            inputs: list of operands
            ret_type: PythoC type (asm returns a value)
        """
        from .types import void

        if len(args) < 2:
            logger.error(
                "llvm_asm() requires at least 2 arguments: (asm_str, constraints)",
                node=node, exc_type=TypeError,
            )

        asm_str = cls._extract_const_str(args[0], "asm_str", node)
        constraints = cls._extract_const_str(args[1], "constraints", node)

        side_effect = True
        ret_type = void
        branches = 0
        positional_operands = []
        for item in args[2:]:
            py = cls._try_get_python_value(item)
            if type(py) is bool:
                side_effect = py
            elif cls._is_pc_type(py):
                ret_type = py
            else:
                positional_operands.append(item)

        kw_inputs = None
        keywords = getattr(args, 'keywords', {})
        if keywords:
            for name, value in keywords.items():
                if name == 'side_effect':
                    se_val = cls._try_get_python_value(value)
                    if type(se_val) is not bool:
                        logger.error(
                            "llvm_asm() side_effect= must be a bool constant",
                            node=node, exc_type=TypeError,
                        )
                    side_effect = se_val
                elif name == 'ret_type':
                    ret_type = visitor.type_resolver.resolve_type_value(value, node)
                elif name == 'inputs':
                    from ..literal_protocol import get_unpack_values
                    kw_inputs = get_unpack_values(visitor, value, node)
                elif name == 'branches' and 'branches' in cls._pc_call_keywords:
                    branches = cls._try_get_python_value(value)
                    if type(branches) is not int or branches < 1:
                        logger.error('Inline assembly branches require a positive constant count',
                                     node=node, exc_type=TypeError)
                else:
                    logger.error(
                        "llvm_asm() unexpected keyword '{}'".format(name),
                        node=node, exc_type=TypeError,
                    )

        if kw_inputs is not None and positional_operands:
            logger.error(
                "llvm_asm() operands given both positionally and as inputs=",
                node=node, exc_type=TypeError,
            )
        input_values = kw_inputs if kw_inputs is not None else positional_operands
        input_values = [
            visitor.type_converter.promote_to_pc_default(value.get_python_value(), node)
            if value.is_python_value() else value
            for value in input_values
        ]

        operands = [ensure_ir(value) for value in input_values]

        logger.debug(
            "llvm_asm asm={!r} constraints={!r} n_inputs={}".format(
                asm_str, constraints, len(operands),
            )
        )

        options = dict(
            return_type=ret_type, side_effect=side_effect,
            element_types=cls._indirect_types(constraints, input_values, visitor, node),
        )
        if branches:
            return _emit_branching_asm(
                visitor, asm_str, constraints, operands, branches, node, **options,
            )
        result = visitor.builder.call_inline_asm(asm_str, constraints, operands, **options)

        if ret_type is void:
            return wrap_value(None, kind='python', type_hint=void)
        return wrap_value(result, kind='value', type_hint=ret_type)

    @classmethod
    def _indirect_types(cls, constraints, operands, visitor, node):
        from .types import ptr, void
        from ..type_converter import get_base_type

        element_types = {}
        index = 0
        for constraint in filter(None, (item.strip() for item in constraints.split(','))):
            if constraint.startswith(('~', '!')):
                continue
            indirect = '*' in constraint
            if constraint.startswith('=') and not indirect:
                continue
            if index >= len(operands):
                logger.error('llvm_asm() constraints require more operands',
                             node=node, exc_type=TypeError)
            if indirect:
                pointer_type = get_base_type(operands[index].type_hint)
                if not isinstance(pointer_type, type) or not issubclass(pointer_type, ptr):
                    logger.error('llvm_asm() indirect operands require a typed pointer',
                                 node=node, exc_type=TypeError)
                pointee = pointer_type._resolve_pointee(visitor.ctx)
                from ..type_resolver import TypeReference
                if pointee is None or pointee is void or isinstance(pointee, (str, TypeReference)):
                    logger.error('llvm_asm() indirect operands require a complete pointee type',
                                 node=node, exc_type=TypeError)
                element_types[index] = pointee
            index += 1
        if index != len(operands):
            logger.error('llvm_asm() operands exceed constraint operands',
                         node=node, exc_type=TypeError)
        return element_types

    @classmethod
    def _is_pc_type(cls, value):
        return isinstance(value, type) and hasattr(value, 'get_llvm_type')

    @classmethod
    def _extract_const_str(cls, arg, param_name, node) -> str:
        """Extract a compile-time string constant from an argument ValueRef."""
        if hasattr(arg, 'get_python_value'):
            val = cls._try_get_python_value(arg)
            if isinstance(val, str):
                return val

        if hasattr(arg, 'constant') and isinstance(getattr(arg, 'constant', None), str):
            return arg.constant

        if hasattr(arg, 'value') and isinstance(arg.value, str):
            return arg.value

        logger.error(
            f"llvm_asm() argument '{param_name}' must be a compile-time string constant, "
            f"got {type(arg).__name__}",
            node=node, exc_type=TypeError,
        )

    @classmethod
    def _try_get_python_value(cls, arg):
        if hasattr(arg, 'get_python_value') and arg.is_python_value():
            return arg.get_python_value()
        return arg


class _llvm_asm_branches(llvm_asm):
    """Return a successor index and any register outputs.

    LLVM 15 exposes the outputs on the fallthrough edge. Taken edges carry
    a zero placeholder on that backend.
    """

    _pc_call_keywords = (*llvm_asm._pc_call_keywords, 'branches')


def _emit_branching_asm(visitor, assembly, constraints, operands, branches, node, **options):
    from .struct import struct
    from .types import i32, void

    builder = visitor._get_cf_builder()
    destinations = [builder.create_block('asm.fallthrough')]
    destinations.extend(builder.create_block('asm.target') for _ in range(branches))
    join = builder.create_block('asm.join')
    result = builder.branch_inline_asm(
        assembly, constraints, operands,
        fallthrough=destinations[0], targets=destinations[1:], **options,
    )
    for destination in destinations:
        builder.position_at_end(destination)
        builder.branch(join)
    builder.position_at_end(join)
    index_type = i32.get_llvm_type(visitor.module.context)
    index = builder.phi(index_type, name='asm.successor')
    for number, destination in enumerate(destinations):
        value = visitor.type_converter.convert(wrap_python_constant(number), i32, node)
        index.add_incoming(ensure_ir(value), destination)
    return_type = options['return_type']
    if return_type is void:
        return wrap_value(index, kind='value', type_hint=i32)

    if not CALLBR_OUTPUTS_ON_TAKEN_EDGES:
        output_type = return_type.get_llvm_type(visitor.module.context)
        output = builder.phi(output_type, name='asm.output')
        output.add_incoming(result, destinations[0])
        empty = visitor.type_converter.create_zero_constant(output_type)
        for destination in destinations[1:]:
            output.add_incoming(empty, destination)
        result = output

    result_type = struct[i32, return_type]
    carrier = builder.aggregate_value(
        result_type, (index, result), node, visitor.module.context,
    )
    return wrap_value(carrier, kind='value', type_hint=result_type)
