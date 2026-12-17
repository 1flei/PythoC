"""
ABI (Application Binary Interface) handling module.

This module implements C ABI conventions for different target architectures.
The key responsibility is to coerce struct types for function arguments and
return values to match what C compilers (like clang/gcc) expect.

LLVM does NOT automatically handle struct ABI - the frontend must do it.
For example, on x86-64, a struct {i32, i32} must be coerced to i64 for
return values, otherwise the generated code will be ABI-incompatible with C.
"""

from .x86_64 import X86_64ABI
from .base import ABIInfo, CoercedType, IntegerExtension
from .varargs import VAArgLowering, get_va_arg_lowering

__all__ = [
    'ABIInfo', 'CoercedType', 'X86_64ABI',
    'get_target_abi', 'VAArgLowering', 'get_va_arg_lowering',
]


def _is_darwin(triple_lower: str) -> bool:
    return 'apple' in triple_lower or 'darwin' in triple_lower


def _uses_aapcs32(triple: str) -> bool:
    arch = triple.lower().split('-')[0]
    return (arch.startswith(('armv', 'thumbv')) and triple.lower().endswith(('eabi', 'eabihf')))


def _abi_target_triple(triple: str | None) -> str:
    if triple is None or triple == 'unknown-unknown-unknown':
        from ...target_layout import configured_target_triple

        return configured_target_triple()
    return triple


def get_target_abi(triple: str | None = None) -> ABIInfo:
    """Get ABI handler for target triple.
    
    Args:
        triple: Target triple (e.g., 'x86_64-unknown-linux-gnu')
                If None, uses the configured object target.
    
    Returns:
        ABIInfo instance for the target.
    """
    triple = _abi_target_triple(triple)
    triple_lower = triple.lower()
    
    # Parse architecture from triple
    arch = triple_lower.split('-')[0]
    
    # Check if Windows target
    is_windows = 'windows' in triple_lower or 'win32' in triple_lower or 'mingw' in triple_lower
    
    if arch in ('x86_64', 'x86-64', 'amd64'):
        # Windows x64 ABI: max 8 bytes in registers
        # System V ABI (Linux/macOS): max 16 bytes in registers
        max_reg_size = 8 if is_windows else 16
        return X86_64ABI(
            max_register_size=max_reg_size,
            integer_extension=IntegerExtension.BOOL if is_windows else IntegerExtension.NARROW,
            use_byval_for_indirect_args=not is_windows,
            pow2_register_sizes=is_windows,
            int64_vectors_in_sse=not any(
                platform in triple_lower for platform in ('apple', 'freebsd', 'scei')
            ),
            triple=triple,
        )
    elif arch in ('aarch64', 'arm64'):
        from .aarch64 import AArch64ABI
        darwin = _is_darwin(triple_lower)
        return AArch64ABI(
            use_adjusted_argument_alignment=is_windows or darwin,
            integer_extension=IntegerExtension.NARROW if darwin else IntegerExtension.NONE,
            triple=triple,
        )
    if _uses_aapcs32(triple):
        from .aarch32 import AArch32ABI
        return AArch32ABI(vfp_arguments=triple_lower.endswith('eabihf'), triple=triple)
    from ...logger import logger

    logger.error(f'No native calling convention for target {triple!r}',
                 node=logger.current_location(), exc_type=ValueError)
