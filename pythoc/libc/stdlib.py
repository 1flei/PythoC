"""
Standard Library Functions (stdlib.h)
"""

from ..decorators import extern
from ..builtin_entities import const, ptr, i8, i32, f64, void, func
from .stddef import size_t
from ._platform import C_LONG, C_ULONG, C_LLONG, C_ULLONG

# Memory management
@extern(lib='c')
def malloc(size: size_t) -> ptr[void]:
    """Allocate memory"""
    pass

@extern(lib='c')
def free(ptr: ptr[void]) -> None:
    """Free allocated memory"""
    pass

@extern(lib='c')
def calloc(count: size_t, size: size_t) -> ptr[void]:
    """Allocate and zero-initialize memory"""
    pass

@extern(lib='c')
def realloc(ptr: ptr[void], size: size_t) -> ptr[void]:
    """Reallocate memory"""
    pass

# Program control
@extern(lib='c', attrs={'noreturn'})
def exit(status: i32) -> None:
    """Exit program"""
    pass

@extern(lib='c', attrs={'noreturn'})
def abort() -> None:
    """Abort program"""
    pass

@extern(lib='c')
def atexit(func: func[void]) -> i32:
    """Register a function to be called at exit"""
    pass

# String conversion
@extern(lib='c')
def atoi(str: ptr[const[i8]]) -> i32:
    """Convert string to integer"""
    pass

@extern(lib='c')
def atol(str: ptr[const[i8]]) -> C_LONG:
    """Convert string to long integer"""
    pass

@extern(lib='c')
def atof(str: ptr[const[i8]]) -> f64:
    """Convert string to double"""
    pass

@extern(lib='c')
def strtol(str: ptr[const[i8]], endptr: ptr[ptr[i8]], base: i32) -> C_LONG:
    """Convert string to long integer"""
    pass

@extern(lib='c')
def strtod(str: ptr[const[i8]], endptr: ptr[ptr[i8]]) -> f64:
    """Convert string to double"""
    pass

# Random numbers
@extern(lib='c')
def rand() -> i32:
    """Generate random number"""
    pass

@extern(lib='c')
def srand(seed: i32) -> None:
    """Seed random number generator"""
    pass

# System interaction
@extern(lib='c')
def system(command: ptr[const[i8]]) -> i32:
    """Execute system command"""
    pass

# P0 additions: env, sort/search, more strto*
@extern(lib='c')
def getenv(name: ptr[const[i8]]) -> ptr[i8]:
    """Get environment variable"""
    pass

@extern(lib='c')
def setenv(name: ptr[const[i8]], value: ptr[const[i8]], overwrite: i32) -> i32:
    """Set an environment variable (POSIX)"""
    pass

@extern(lib='c')
def unsetenv(name: ptr[const[i8]]) -> i32:
    """Unset an environment variable (POSIX)"""
    pass

@extern(lib='c')
def qsort(base: ptr[void], nmemb: size_t, size: size_t, compar: ptr[void]) -> None:
    """Sort array with comparator (function pointer approximated as ptr[void])"""
    pass

@extern(lib='c')
def bsearch(key: ptr[const[void]], base: ptr[const[void]], nmemb: size_t, size: size_t,
            compar: ptr[void]) -> ptr[void]:
    """Binary search in array (function pointer approximated as ptr[void])"""
    pass

@extern(lib='c')
def strtoul(str: ptr[const[i8]], endptr: ptr[ptr[i8]], base: i32) -> C_ULONG:
    """Convert string to unsigned long."""
    pass

@extern(lib='c')
def strtoll(str: ptr[const[i8]], endptr: ptr[ptr[i8]], base: i32) -> C_LLONG:
    """Convert string to long long."""
    pass

@extern(lib='c')
def strtoull(str: ptr[const[i8]], endptr: ptr[ptr[i8]], base: i32) -> C_ULLONG:
    """Convert string to unsigned long long."""
    pass


@extern(lib='c')
def realpath(path: ptr[const[i8]], resolved_path: ptr[i8]) -> ptr[i8]:
    """Resolve a pathname to an absolute path"""
    pass
