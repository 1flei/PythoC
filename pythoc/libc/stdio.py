"""
Standard I/O Library Functions (stdio.h)
"""

from ..decorators import compile, extern, extern_global
from ..builtin_entities import const, ptr, i8, i32, u32, void
from ..forward_ref import mark_type_defined
from ._platform import IS_MACOS, IS_WINDOWS
from ._platform import C_LONG
from .stddef import size_t

# FILE is an opaque stdio stream type.  Exposing it as a named alias lets
# generated code use ``ptr[FILE]`` while keeping the actual representation as
# an opaque byte pointer.
FILE = i8
mark_type_defined("FILE", FILE)

__all__ = [
    'FILE',
    'printf', 'scanf', 'puts', 'getchar', 'getc', 'putchar',
    'fopen', 'fclose', 'freopen', 'remove', 'fdopen',
    'fread', 'fwrite', 'fgets', 'fputs', 'fprintf', 'fscanf', 'fflush',
    'fileno',
    'standard_stream',
    'perror', 'fseek', 'ftell', 'rewind', 'ferror', 'feof', 'clearerr',
    'setvbuf', 'setbuf', 'fgetc', 'fputc', 'ungetc',
    'sprintf', 'snprintf', 'vprintf', 'vfprintf', 'vsnprintf',
    'sscanf', 'popen', 'pclose',
]

# Input/Output functions
@extern(lib='c')
def printf(format: ptr[const[i8]], *args) -> i32:
    """Print formatted output to stdout"""
    pass

@extern(lib='c')
def scanf(format: ptr[const[i8]], *args) -> i32:
    """Read formatted input from stdin"""
    pass

@extern(lib='c')
def puts(s: ptr[const[i8]]) -> i32:
    """Write string to stdout with newline"""
    pass

@extern(lib='c')
def getchar() -> i32:
    """Read a character from stdin"""
    pass

@extern(lib='c')
def getc(stream: ptr[i8]) -> i32:
    """Read a character from a stream"""
    pass

@extern(lib='c')
def putchar(c: i32) -> i32:
    """Write a character to stdout"""
    pass

# File operations (simplified signatures)
@extern(lib='c')
def fopen(filename: ptr[const[i8]], mode: ptr[const[i8]]) -> ptr[i8]:
    """Open a file"""
    pass

@extern(lib='c')
def fclose(stream: ptr[i8]) -> i32:
    """Close a file"""
    pass

@extern(lib='c')
def remove(filename: ptr[const[i8]]) -> i32:
    """Remove a file"""
    pass

@extern(lib='c')
def freopen(filename: ptr[const[i8]], mode: ptr[const[i8]], stream: ptr[i8]) -> ptr[i8]:
    """Reopen a file using a different file name/mode."""
    pass

@extern(lib='c')
def fdopen(fd: i32, mode: ptr[const[i8]]) -> ptr[i8]:
    """Open a stream from an existing file descriptor."""
    pass

@extern(lib='c')
def fread(ptr: ptr[void], size: size_t, count: size_t, stream: ptr[i8]) -> size_t:
    """Read data from file"""
    pass

@extern(lib='c')
def fwrite(ptr: ptr[const[void]], size: size_t, count: size_t, stream: ptr[i8]) -> size_t:
    """Write data to file"""
    pass

@extern(lib='c')
def fgets(s: ptr[i8], size: i32, stream: ptr[i8]) -> ptr[i8]:
    """Read string from file"""
    pass

@extern(lib='c')
def fputs(s: ptr[const[i8]], stream: ptr[i8]) -> i32:
    """Write string to file"""
    pass

@extern(lib='c')
def fprintf(stream: ptr[i8], format: ptr[const[i8]], *args) -> i32:
    """Print formatted output to file"""
    pass

@extern(lib='c')
def fscanf(stream: ptr[i8], format: ptr[const[i8]], *args) -> i32:
    """Read formatted input from file"""
    pass


@extern(lib='c')
def sscanf(s: ptr[const[i8]], format: ptr[const[i8]], *args) -> i32:
    """Read formatted input from a string"""
    pass


@extern(lib='c')
def popen(command: ptr[const[i8]], mode: ptr[const[i8]]) -> ptr[FILE]:
    """Open a pipe to a subprocess"""
    pass


@extern(lib='c')
def pclose(stream: ptr[FILE]) -> i32:
    """Close a pipe opened by popen"""
    pass

@extern(lib='c')
def fflush(stream: ptr[i8]) -> i32:
    """Flush file buffer"""
    pass

@extern(lib='c')
def fileno(stream: ptr[i8]) -> i32:
    """Return the integer file descriptor underlying a stream"""
    pass

# Linux (glibc/musl) exposes stdin/stdout/stderr as global FILE* *data*
# symbols (``extern FILE *stderr;``).  Reading one is a load from the
# external global, not a call; extern_global binds each name to the
# global's address, so uses inside @compile load the FILE* value.
# On macOS the same three FILE* globals exist under the __stdinp /
# __stdoutp / __stderrp names (the C preprocessor maps stdin/stdout/stderr
# onto them); bind the plain names to those symbols there.
if IS_WINDOWS:
    @extern(lib='c')
    def __acrt_iob_func(index: u32) -> ptr[FILE]:
        """Return a Universal CRT standard stream by index (0, 1 or 2)."""
        pass

    @compile
    def standard_stream(index: u32) -> ptr[FILE]:
        return __acrt_iob_func(index)

    __all__.append('__acrt_iob_func')
elif IS_MACOS:
    stdin = extern_global(ptr[FILE], '__stdinp', lib='c')
    stdout = extern_global(ptr[FILE], '__stdoutp', lib='c')
    stderr = extern_global(ptr[FILE], '__stderrp', lib='c')
else:
    stdin = extern_global(ptr[FILE], 'stdin', lib='c')
    stdout = extern_global(ptr[FILE], 'stdout', lib='c')
    stderr = extern_global(ptr[FILE], 'stderr', lib='c')

if not IS_WINDOWS:
    __stdinp = stdin
    __stdoutp = stdout
    __stderrp = stderr
    __all__.extend(('stdin', 'stdout', 'stderr',
                    '__stdinp', '__stdoutp', '__stderrp'))

    @compile
    def standard_stream(index: u32) -> ptr[FILE]:
        """Return stdin, stdout or stderr for an index of 0, 1 or 2."""
        if index == 0:
            return stdin
        if index == 1:
            return stdout
        return stderr


# P0 additions: buffering, seeking, char IO, formatted to buffers
@extern(lib='c')
def perror(s: ptr[const[i8]]) -> void:
    """Print a system error message to stderr"""
    pass


@extern(lib='c')
def fseek(stream: ptr[i8], offset: C_LONG, whence: i32) -> i32:
    """Reposition stream position indicator"""
    pass

@extern(lib='c')
def ftell(stream: ptr[i8]) -> C_LONG:
    """Obtain current value of the file position indicator"""
    pass

@extern(lib='c')
def rewind(stream: ptr[i8]) -> None:
    """Set file position to the beginning of the file"""
    pass

@extern(lib='c')
def ferror(stream: ptr[i8]) -> i32:
    """Test error indicator for a stream"""
    pass

@extern(lib='c')
def feof(stream: ptr[i8]) -> i32:
    """Test end-of-file indicator for a stream"""
    pass

@extern(lib='c')
def clearerr(stream: ptr[i8]) -> None:
    """Clear error and EOF indicators for a stream"""
    pass

@extern(lib='c')
def setvbuf(stream: ptr[i8], buf: ptr[i8], mode: i32, size: size_t) -> i32:
    """Set buffering mode and buffer"""
    pass

@extern(lib='c')
def setbuf(stream: ptr[i8], buf: ptr[i8]) -> None:
    """Set buffer for a file stream"""
    pass

@extern(lib='c')
def fgetc(stream: ptr[i8]) -> i32:
    """Get next character from stream"""
    pass

@extern(lib='c')
def fputc(c: i32, stream: ptr[i8]) -> i32:
    """Write character to stream"""
    pass

@extern(lib='c')
def ungetc(c: i32, stream: ptr[i8]) -> i32:
    """Push character back onto stream"""
    pass

@extern(lib='c')
def sprintf(s: ptr[i8], format: ptr[const[i8]], *args) -> i32:
    """Write formatted output to string"""
    pass

@extern(lib='c')
def snprintf(s: ptr[i8], n: size_t, format: ptr[const[i8]], *args) -> i32:
    """Write formatted output to sized buffer"""
    pass

@extern(lib='c')
def vprintf(format: ptr[const[i8]], ap: ptr[i8]) -> i32:
    """Formatted print using va_list"""
    pass

@extern(lib='c')
def vfprintf(stream: ptr[i8], format: ptr[const[i8]], ap: ptr[i8]) -> i32:
    """Formatted file print using va_list"""
    pass

@extern(lib='c')
def vsnprintf(s: ptr[i8], n: size_t, format: ptr[const[i8]], ap: ptr[i8]) -> i32:
    """Formatted to sized buffer using va_list"""
    pass
