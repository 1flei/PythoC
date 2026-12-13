"""Atomic, bit and SIMD operations, float constants and inline assembly."""

from .builtin_entities.atomic import (
    atomic_cas,
    atomic_exchange,
    atomic_fence,
    atomic_fetch_add,
    atomic_fetch_and,
    atomic_fetch_or,
    atomic_fetch_sub,
    atomic_load,
    atomic_store,
)
from .builtin_entities.bitops import bswap, ctlz, cttz, popcount
from .builtin_entities.float_constants import inf, inff, nan, nanf
from .builtin_entities.llvm_asm import llvm_asm
from .builtin_entities.simd import (
    simd_bf16_dot,
    simd_bf16_dot_packed,
    simd_f32_to_bf16,
    simd_fma,
    simd_load,
    simd_reduce_add,
    simd_reduce_max,
    simd_splat,
    simd_store,
)

__all__ = [
    'atomic_load', 'atomic_store', 'atomic_fetch_add', 'atomic_fetch_sub',
    'atomic_fetch_and', 'atomic_fetch_or', 'atomic_exchange', 'atomic_cas',
    'atomic_fence',
    'simd_splat', 'simd_load', 'simd_store', 'simd_fma', 'simd_reduce_add',
    'simd_reduce_max', 'simd_bf16_dot', 'simd_bf16_dot_packed',
    'simd_f32_to_bf16',
    'bswap', 'popcount', 'ctlz', 'cttz',
    'inf', 'inff', 'nan', 'nanf',
    'llvm_asm',
]
