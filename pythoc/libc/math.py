"""
Mathematical Functions (math.h)
"""

from ..decorators import compile, extern
from ..builtin_entities import f32, f64, i32, ptr, u32, u64, union
from ._platform import IS_MACOS

# Trigonometric functions
@extern(lib='m')
def sin(x: f64) -> f64:
    """Sine function"""
    pass

@extern(lib='m')
def cos(x: f64) -> f64:
    """Cosine function"""
    pass

@extern(lib='m')
def tan(x: f64) -> f64:
    """Tangent function"""
    pass

@extern(lib='m')
def asin(x: f64) -> f64:
    """Arc sine function"""
    pass

@extern(lib='m')
def acos(x: f64) -> f64:
    """Arc cosine function"""
    pass

@extern(lib='m')
def atan(x: f64) -> f64:
    """Arc tangent function"""
    pass

@extern(lib='m')
def atan2(y: f64, x: f64) -> f64:
    """Arc tangent of y/x"""
    pass

# Hyperbolic functions
@extern(lib='m')
def sinh(x: f64) -> f64:
    """Hyperbolic sine"""
    pass

@extern(lib='m')
def cosh(x: f64) -> f64:
    """Hyperbolic cosine"""
    pass

@extern(lib='m')
def tanh(x: f64) -> f64:
    """Hyperbolic tangent"""
    pass

# Exponential and logarithmic functions
@extern(lib='m')
def exp(x: f64) -> f64:
    """Exponential function"""
    pass

@extern(lib='m')
def log(x: f64) -> f64:
    """Natural logarithm"""
    pass

@extern(lib='m')
def log10(x: f64) -> f64:
    """Base-10 logarithm"""
    pass

@extern(lib='m')
def pow(x: f64, y: f64) -> f64:
    """Power function"""
    # Returns computed result at runtime
    # Will generate actual pow call at compile time
    import math
    try:
        return math.pow(float(x), float(y))
    except (TypeError, ValueError):
        return 0.0

@extern(lib='m')
def sqrt(x: f64) -> f64:
    """Square root"""
    pass

# Rounding and remainder functions
@extern(lib='m')
def ceil(x: f64) -> f64:
    """Ceiling function"""
    pass

@extern(lib='m')
def floor(x: f64) -> f64:
    """Floor function"""
    pass

@extern(lib='m')
def fabs(x: f64) -> f64:
    """Absolute value"""
    pass

@extern(lib='m')
def fmod(x: f64, y: f64) -> f64:
    """Floating-point remainder"""
    pass

# P0 additions
@extern(lib='m')
def trunc(x: f64) -> f64: pass

@extern(lib='m')
def round(x: f64) -> f64: pass

@extern(lib='m')
def modf(x: f64, integral: ptr[f64]) -> f64:
    """Return the fraction and write the integral part through a pointer."""
    pass

@extern(lib='m')
def hypot(x: f64, y: f64) -> f64: pass

@extern(lib='m')
def log1p(x: f64) -> f64: pass

@extern(lib='m')
def expm1(x: f64) -> f64: pass

# C99 additions
@extern(lib='m')
def log2(x: f64) -> f64: pass

@extern(lib='m')
def copysign(x: f64, y: f64) -> f64: pass

@extern(lib='m')
def acosh(x: f64) -> f64: pass

@extern(lib='m')
def asinh(x: f64) -> f64: pass

@extern(lib='m')
def atanh(x: f64) -> f64: pass

@extern(lib='m')
def erf(x: f64) -> f64: pass

@extern(lib='m')
def erfc(x: f64) -> f64: pass

@extern(lib='m')
def lgamma(x: f64) -> f64: pass

@extern(lib='m')
def tgamma(x: f64) -> f64: pass

@extern(lib='m')
def cbrt(x: f64) -> f64: pass

@extern(lib='m')
def ldexp(x: f64, exp: i32) -> f64:
    """Multiply x by 2^exp."""
    pass

@extern(lib='m')
def frexp(x: f64, exp: ptr[i32]) -> f64:
    """Decompose x into a normalized fraction and an integer exponent."""
    pass


@extern(lib='m')
def ldexpl(x: f64, exp: i32) -> f64:
    """long double variant of ldexp; mapped to f64 on targets without long double."""
    pass


# macOS exports these float/double helpers; other hosts use native shims.
__all__ = [
    'frexp', '__inline_isinff', '__inline_isinfd', '__inline_isinfl',
    '__inline_isnanf', '__inline_isnand', '__inline_isnanl',
    '__inline_isfinitef', '__inline_isfinited', '__inline_isfinitel',
    'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'atan2',
    'sinh', 'cosh', 'tanh', 'exp', 'log', 'log10', 'pow', 'sqrt',
    'ceil', 'floor', 'fabs', 'fmod', 'trunc', 'round', 'modf', 'hypot',
    'log1p', 'expm1', 'log2', 'copysign', 'acosh', 'asinh', 'atanh',
    'erf', 'erfc', 'lgamma', 'tgamma', 'cbrt', 'ldexp', 'ldexpl',
]


if IS_MACOS:
    @extern(lib='c')
    def __inline_isinff(x: f32) -> i32:
        pass

    @extern(lib='c')
    def __inline_isinfd(x: f64) -> i32:
        pass

    @extern(lib='c')
    def __inline_isnanf(x: f32) -> i32:
        pass

    @extern(lib='c')
    def __inline_isnand(x: f64) -> i32:
        pass

else:
    from ..ops import inf, inff

    @compile
    def __inline_isinff(x: f32) -> i32:
        return i32((x == inff) or (x == -inff))

    @compile
    def __inline_isinfd(x: f64) -> i32:
        return i32((x == inf) or (x == -inf))

    @compile
    def __inline_isnanf(x: f32) -> i32:
        return i32(x != x)

    @compile
    def __inline_isnand(x: f64) -> i32:
        return i32(x != x)


# PythoC represents these long-double spellings as f64, not a host x87 ABI.
@compile
def __inline_isinfl(x: f64) -> i32:
    return __inline_isinfd(x)


@compile
def __inline_isnanl(x: f64) -> i32:
    return __inline_isnand(x)


@compile
def __inline_isfinitef(x: f32) -> i32:
    bits: union[f32, u32]
    bits[0] = x
    return i32((bits[1] & u32(0x7f800000)) != u32(0x7f800000))


@compile
def __inline_isfinited(x: f64) -> i32:
    bits: union[f64, u64]
    bits[0] = x
    exponent: u64 = bits[1] & u64(0x7ff0000000000000)
    return i32(exponent != u64(0x7ff0000000000000))


@compile
def __inline_isfinitel(x: f64) -> i32:
    """Use the existing f64 model of long-double compatibility helpers."""
    return __inline_isfinited(x)
