"""
String Manipulation Functions (string.h)
"""

from ..decorators import extern
from ..builtin_entities import const, ptr, i8, i32, void
from .stddef import size_t

# String length
@extern(lib='c')
def strerror(errnum: i32) -> ptr[i8]:
    """Return a string describing an error number"""
    pass


@extern(lib='c')
def strlen(s: ptr[const[i8]]) -> size_t:
    """Get string length"""
    pass

# String copying
@extern(lib='c')
def strcpy(dest: ptr[i8], src: ptr[const[i8]]) -> ptr[i8]:
    """Copy string"""
    pass

@extern(lib='c')
def strncpy(dest: ptr[i8], src: ptr[const[i8]], n: size_t) -> ptr[i8]:
    """Copy string with limit"""
    pass


@extern(lib='c')
def strdup(s: ptr[const[i8]]) -> ptr[i8]:
    """Duplicate string (allocates with malloc)."""
    pass

# String concatenation
@extern(lib='c')
def strcat(dest: ptr[i8], src: ptr[const[i8]]) -> ptr[i8]:
    """Concatenate strings"""
    pass

@extern(lib='c')
def strncat(dest: ptr[i8], src: ptr[const[i8]], n: size_t) -> ptr[i8]:
    """Concatenate strings with limit"""
    pass

# String comparison
@extern(lib='c')
def strcmp(s1: ptr[const[i8]], s2: ptr[const[i8]]) -> i32:
    """Compare strings"""
    pass

@extern(lib='c')
def strncmp(s1: ptr[const[i8]], s2: ptr[const[i8]], n: size_t) -> i32:
    """Compare strings with limit"""
    pass

# String searching
@extern(lib='c')
def strchr(s: ptr[const[i8]], c: i32) -> ptr[i8]:
    """Find character in string"""
    pass

@extern(lib='c')
def strstr(haystack: ptr[const[i8]], needle: ptr[const[i8]]) -> ptr[i8]:
    """Find substring"""
    pass

# Memory operations
@extern(lib='c')
def memcpy(dest: ptr[void], src: ptr[const[void]], n: size_t) -> ptr[void]:
    """Copy memory block"""
    pass

@extern(lib='c')
def mempcpy(dest: ptr[void], src: ptr[const[void]], n: size_t) -> ptr[void]:
    """Copy n bytes and return the destination advanced by n bytes."""
    pass

@extern(lib='c')
def memset(s: ptr[void], c: i32, n: size_t) -> ptr[void]:
    """Fill memory with constant byte"""
    pass

@extern(lib='c')
def memcmp(s1: ptr[const[void]], s2: ptr[const[void]], n: size_t) -> i32:
    """Compare memory blocks"""
    pass

@extern(lib='c')
def memmove(dest: ptr[void], src: ptr[const[void]], n: size_t) -> ptr[void]:
    """Move memory block (handles overlap)"""
    pass

@extern(lib='c')
def memchr(s: ptr[const[void]], c: i32, n: size_t) -> ptr[void]:
    """Locate byte in memory"""
    pass

# P0 additions: token/suffix searches/spans
@extern(lib='c')
def strtok(s: ptr[i8], delim: ptr[const[i8]]) -> ptr[i8]:
    """Tokenize string (not thread-safe)"""
    pass

@extern(lib='c')
def strtok_r(s: ptr[i8], delim: ptr[const[i8]], saveptr: ptr[ptr[i8]]) -> ptr[i8]:
    """Tokenize string (reentrant)"""
    pass

@extern(lib='c')
def strrchr(s: ptr[const[i8]], c: i32) -> ptr[i8]:
    """Find last occurrence of character"""
    pass

@extern(lib='c')
def strspn(s: ptr[const[i8]], accept: ptr[const[i8]]) -> size_t:
    """Span of characters in accept"""
    pass

@extern(lib='c')
def strcspn(s: ptr[const[i8]], reject: ptr[const[i8]]) -> size_t:
    """Span of characters not in reject"""
    pass

@extern(lib='c')
def strpbrk(s: ptr[const[i8]], accept: ptr[const[i8]]) -> ptr[i8]:
    """Search any of a set of bytes"""
    pass
