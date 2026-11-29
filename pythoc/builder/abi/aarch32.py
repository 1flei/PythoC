"""Aggregate classification for the AArch32 procedure call standard."""

from llvmlite import ir

from .base import ABIInfo, CoercedType, PassingKind


class AArch32ABI(ABIInfo):
    def __init__(self, *, vfp_arguments=False, triple=None):
        super().__init__(triple=triple)
        self._vfp_arguments = vfp_arguments

    def classify_signature(self, param_types, return_type, module_context, *, var_arg=False):
        # AAPCS32 variadic procedures use the base calling convention.
        if var_arg and self._vfp_arguments:
            return AArch32ABI(triple=self._triple).classify_signature(
                param_types, return_type, module_context)
        return super().classify_signature(param_types, return_type, module_context)

    def _classify(self, pc_type, llvm_type, module_context, *, is_return):
        direct = CoercedType(PassingKind.DIRECT, original_type=llvm_type, is_return=is_return)
        if not self.is_aggregate_type(llvm_type):
            if isinstance(llvm_type, ir.IntType) and llvm_type.width < 32 and pc_type is not None:
                from ...type_converter import get_base_type

                signed = getattr(get_base_type(pc_type), '_is_signed', None)
                if signed is not None:
                    direct.extension = 'signext' if signed else 'zeroext'
            return direct

        size = self.get_type_size(llvm_type)
        if size == 0:
            return direct
        if self._vfp_arguments:
            homogeneous = self._homogeneous_carrier(pc_type, llvm_type, module_context, size)
            if homogeneous is not None:
                return CoercedType(PassingKind.COERCE, homogeneous, llvm_type, is_return)

        if is_return:
            if size > 4:
                return CoercedType(PassingKind.INDIRECT, original_type=llvm_type, is_return=True)
            bits = 8 if size == 1 else 16 if size == 2 else 32
            carrier = ir.IntType(bits)
        else:
            alignment = self.get_type_alignment(llvm_type)
            word = 8 if alignment >= 8 else 4
            carrier = ir.ArrayType(ir.IntType(8 * word), (size + word - 1) // word)
        return CoercedType(PassingKind.COERCE, carrier, llvm_type, is_return)

    def _homogeneous_carrier(self, pc_type, llvm_type, module_context, size):
        if size > 64:
            return None
        fields = set()
        for offset, field, width in self._abi_fields(pc_type, llvm_type, module_context):
            if self.is_aggregate_type(field):
                continue
            if isinstance(field, ir.VectorType) and width in (8, 16):
                # Short vectors of the same width are homogeneous across element types.
                field = ir.VectorType(ir.IntType(32), width // 4)
            elif not isinstance(field, (ir.FloatType, ir.DoubleType)):
                return None
            fields.add((offset, field))
        if not 1 <= len(fields) <= 4:
            return None
        first = next(iter(fields))[1]
        width = self.get_type_size(first)
        if size != width * len(fields):
            return None
        if fields != {(i * width, first) for i in range(len(fields))}:
            return None
        return first if len(fields) == 1 else ir.ArrayType(first, len(fields))
