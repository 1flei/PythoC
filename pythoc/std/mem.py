# varargs ABI v2
"""
Standard Memory Effect Library

Provides effect-based memory allocation with default libc implementation.

Effect API (via effect.mem):
- effect.mem.malloc(size: u64) -> ptr[void]                        : Allocate heap memory
- effect.mem.realloc(p: ptr[void], size: u64) -> ptr[void]         : Resize, preserving contents
- effect.mem.free(p: ptr[void]) -> void                            : Free heap memory
- effect.mem.lmalloc(size: u64) -> struct[ptr[void], MemProof]     : Allocate with linear token
- effect.mem.lfree(p: ptr[void], t: MemProof) -> void              : Free and consume linear token

Types:
- MemProof: refined[linear, "MemProof"] - linear token for memory tracking

Design:
    malloc/realloc/free form one provider family: never pass an allocation to
    a different provider's realloc or free. realloc(nullptr, n) allocates;
    realloc(p, 0) frees and returns null. A successful resize preserves the
    first min(old_size, new_size) bytes. On failure, the old block stays valid.

    lmalloc/lfree use MemProof (a refined linear type) for compile-time resource tracking.
    Using a refined type instead of raw linear allows distinguishing memory tokens
    from other linear resources (e.g., file handles).
    The token must be consumed exactly once via lfree, ensuring memory is freed.
    Forgetting to call lfree is a compile-time error.

Usage:
    # Use memory allocation via effect
    from pythoc import compile, effect
    from pythoc.std import mem  # Sets up default mem effect

    @compile
    def create_buffer(n: u64) -> ptr[void]:
        return effect.mem.malloc(n)

    @compile
    def safe_alloc(n: u64) -> struct[ptr[void], mem.MemProof]:
        return effect.mem.lmalloc(n)

    @compile
    def safe_free(p: ptr[void], t: mem.MemProof) -> void:
        effect.mem.lfree(p, t)
"""

from pythoc import (
    compile, effect, u64, ptr, void, linear, struct, consume, refined, assume,
    nullptr,
)
from pythoc.libc.stdlib import (
    malloc as libc_malloc, realloc as libc_realloc, free as libc_free,
)


__all__ = ['DefaultMem', 'MemProof']


MemProof = refined[linear, "MemProof"]


@compile
class DefaultMem:
    """Default memory provider backed by the host C allocator."""

    def malloc(size: u64) -> ptr[void]:
        return libc_malloc(size)

    def realloc(p: ptr[void], size: u64) -> ptr[void]:
        """Resize an allocation. Zero frees it and failure leaves it valid."""
        if size == u64(0):
            libc_free(p)
            return nullptr
        return libc_realloc(p, size)

    def free(p: ptr[void]) -> void:
        libc_free(p)

    def lmalloc(size: u64) -> struct[ptr[void], MemProof]:
        return libc_malloc(size), assume(linear(), "MemProof")

    def lfree(p: ptr[void], t: MemProof) -> void:
        libc_free(p)
        consume(t)


effect.default(mem=DefaultMem)
