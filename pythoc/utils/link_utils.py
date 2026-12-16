"""
Linker utilities for PC compiler

Provides unified linker functionality for both executables and shared libraries.
Supports multiple linkers including gcc, clang, and zig for cross-platform compatibility.
"""

from ..config import config
import ctypes
import hashlib
import os
import sys
import struct
import shutil
import shlex
import subprocess
import threading
import time
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Set
from contextlib import ExitStack, contextmanager
from .c_runtime import load_c_runtime


# Version marker for shared-library link semantics.  Written to a
# ``<output>.linkschema`` sidecar when a shared library is linked; an
# existing output whose stamp is missing or older is relinked once.
# v2: registry link objects (cimport compile_sources products) are no
# longer statically linked into every JIT group .so on POSIX; they are
# provided by the process-global extern-objects bundle instead (see
# ensure_link_objects_loaded).
LINK_SCHEMA_VERSION = '3'


def _link_schema_stamp_path(output_file: str) -> str:
    return output_file + '.linkschema'


def read_link_schema_stamp(output_file: str) -> Optional[str]:
    try:
        with open(_link_schema_stamp_path(output_file), 'r',
                  encoding='utf-8') as f:
            return f.read().strip()
    except OSError:
        return None


def write_link_schema_stamp(output_file: str) -> None:
    try:
        with open(_link_schema_stamp_path(output_file), 'w',
                  encoding='utf-8') as f:
            f.write(LINK_SCHEMA_VERSION)
    except OSError:
        pass


def shared_link_schema_stale(output_file: str) -> bool:
    """Return whether a shared-library output predates the link schema.

    Only relevant while the process has registered link objects (e.g. from
    cimport compile_sources): those are no longer statically linked into
    every group .so on POSIX, so older outputs that may still contain a
    private copy of the object definitions must be relinked once.
    Processes without registered link objects are unaffected and never
    trigger relinks through this check.
    """
    if sys.platform == 'win32':
        return False
    from ..registry import get_unified_registry
    if not get_unified_registry().get_link_objects():
        return False
    return read_link_schema_stamp(output_file) != LINK_SCHEMA_VERSION


@lru_cache(maxsize=None)
def _which_cached(name: str) -> Optional[str]:
    """Cached shutil.which() — avoids repeated PATH scans (expensive on Windows)."""
    return shutil.which(name)


@lru_cache(maxsize=None)
def _resolve_zig_exe() -> Optional[str]:
    """Resolve the native zig executable path from the ziglang pip package.

    On Windows, ``python-zig`` is a thin Python wrapper that spawns
    ``zig.exe`` as a subprocess.  Each invocation pays the Python
    interpreter startup cost (~0.15 s).  By calling ``zig.exe`` directly
    we eliminate that overhead — critical when there are 50-100 link
    operations in a single build.

    Returns the absolute path to ``zig.exe`` (or ``zig`` on other
    platforms) if available, otherwise ``None``.
    """
    try:
        import ziglang
        exe_name = 'zig.exe' if sys.platform == 'win32' else 'zig'
        zig_path = os.path.join(os.path.dirname(ziglang.__file__), exe_name)
        if os.path.isfile(zig_path):
            return zig_path
    except ImportError:
        pass
    return None


def _zig_tool_cmd(subcommand: str) -> Optional[List[str]]:
    """Return the command list to invoke a zig sub-tool (``cc``, ``dlltool``, …).

    Prefers the native ``zig.exe <sub>`` when available (faster),
    falls back to ``python-zig <sub>``.
    """
    exe = _resolve_zig_exe()
    if exe:
        return [exe, subcommand]
    if _which_cached('python-zig'):
        return ['python-zig', subcommand]
    return None


def _read_coff_exports(obj_path: str) -> Dict[str, bool]:
    """Read exported (global defined) symbols from a COFF ``.o`` file.

    This is a pure-Python replacement for ``llvm-nm -g --defined-only``,
    avoiding a ~0.1-0.4 s subprocess overhead **per call** on Windows.
    The COFF object format is straightforward: a fixed header followed by
    section headers and a symbol table with an appended string table.

    Map each exported symbol to whether it names data.
    """
    try:
        with open(obj_path, 'rb') as f:
            data = f.read()
    except (OSError, IOError):
        return {}

    if len(data) < 20:
        return {}

    # COFF header: Machine(2) NumSections(2) TimeDateStamp(4)
    #              PointerToSymbolTable(4) NumberOfSymbols(4) ...
    sym_table_offset = struct.unpack_from('<I', data, 8)[0]
    num_symbols = struct.unpack_from('<I', data, 12)[0]

    if sym_table_offset == 0 or num_symbols == 0:
        return {}

    # String table starts immediately after the symbol table.
    # Each symbol entry is 18 bytes.
    string_table_offset = sym_table_offset + num_symbols * 18

    num_sections = struct.unpack_from('<H', data, 2)[0]
    section_headers = 20 + struct.unpack_from('<H', data, 16)[0]
    if section_headers + num_sections * 40 > sym_table_offset:
        return {}
    is_data = {}
    for index in range(num_sections):
        flags = struct.unpack_from('<I', data, section_headers + index * 40 + 36)[0]
        is_data[index + 1] = not (flags & 0x20)  # IMAGE_SCN_CNT_CODE
    exports: Dict[str, bool] = {}
    i = 0
    while i < num_symbols:
        entry_offset = sym_table_offset + i * 18
        if entry_offset + 18 > len(data):
            break

        name_bytes = data[entry_offset:entry_offset + 8]

        # Decode symbol name
        if name_bytes[:4] == b'\x00\x00\x00\x00':
            # Long name: offset into string table
            str_offset = struct.unpack_from('<I', name_bytes, 4)[0]
            abs_offset = string_table_offset + str_offset
            if abs_offset < len(data):
                end = data.index(b'\x00', abs_offset) if b'\x00' in data[abs_offset:] else len(data)
                name = data[abs_offset:end].decode('utf-8', errors='replace')
            else:
                name = ''
        else:
            name = name_bytes.rstrip(b'\x00').decode('utf-8', errors='replace')

        # SectionNumber (2 bytes, signed), Type (2 bytes),
        # StorageClass (1 byte), NumberOfAuxSymbols (1 byte)
        section_num = struct.unpack_from('<h', data, entry_offset + 12)[0]
        storage_class = data[entry_offset + 16]
        num_aux = data[entry_offset + 17]

        if storage_class == 105 and num_aux:  # IMAGE_SYM_CLASS_WEAK_EXTERNAL
            target = struct.unpack_from('<I', data, entry_offset + 18)[0]
            if target < num_symbols:
                section_num = struct.unpack_from('<h', data, sym_table_offset + target * 18 + 12)[0]
        if (storage_class in (2, 105) and section_num in is_data
                and name and not name.startswith(('.', '$'))):
            exports[name] = is_data[section_num]

        i += 1 + num_aux

    return exports


@lru_cache(maxsize=1)
def _errno_slot_accessor():
    """Return the current thread's C errno slot accessor when available."""
    libc = load_c_runtime()
    if sys.platform == 'darwin':
        name = '__error'
    elif sys.platform == 'win32':
        name = '_errno'
    else:
        name = '__errno_location'
    accessor = getattr(libc, name, None)
    if accessor is None:
        return None
    accessor.restype = ctypes.POINTER(ctypes.c_int)
    return accessor


@contextmanager
def _preserve_c_errno():
    """Restore the thread's C errno to its entry value on exit."""
    accessor = _errno_slot_accessor()
    if accessor is None:
        yield
        return
    slot = accessor()
    saved = slot.contents.value
    try:
        yield
    finally:
        slot.contents.value = saved


# Platform-specific file locking
if sys.platform == 'win32':
    import msvcrt
    
    @contextmanager
    def file_lock(lockfile_path: str, timeout: float = 60.0):
        """Windows file locking using msvcrt."""
        lockfile = None
        start_time = time.time()
        
        try:
            lock_dir = os.path.dirname(lockfile_path)
            if lock_dir and not os.path.exists(lock_dir):
                os.makedirs(lock_dir, exist_ok=True)
            
            with _preserve_c_errno():
                while True:
                    try:
                        lockfile = open(lockfile_path, 'a+')
                        lockfile.seek(0)
                        msvcrt.locking(
                            lockfile.fileno(),
                            msvcrt.LK_NBLCK,
                            1,
                        )
                        break
                    except (IOError, OSError):
                        if lockfile:
                            lockfile.close()
                            lockfile = None

                        if time.time() - start_time > timeout:
                            raise TimeoutError(
                                "Failed to acquire lock on {} within {}s"
                                .format(lockfile_path, timeout)
                            )

                        elapsed = time.time() - start_time
                        wait_time = min(
                            0.01 * (2 ** min(elapsed / 0.1, 5)),
                            0.5,
                        )
                        time.sleep(wait_time)
            
            yield
            
        finally:
            if lockfile:
                try:
                    with _preserve_c_errno():
                        lockfile.seek(0)
                        msvcrt.locking(lockfile.fileno(), msvcrt.LK_UNLCK, 1)
                        lockfile.close()
                except Exception:
                    pass
else:
    import fcntl
    
    @contextmanager
    def file_lock(lockfile_path: str, timeout: float = 60.0):
        """Unix file locking using fcntl."""
        lockfile = None
        start_time = time.time()
        
        try:
            lock_dir = os.path.dirname(lockfile_path)
            if lock_dir and not os.path.exists(lock_dir):
                os.makedirs(lock_dir, exist_ok=True)
            
            with _preserve_c_errno():
                while True:
                    try:
                        lockfile = open(lockfile_path, 'a')
                        fcntl.flock(
                            lockfile.fileno(),
                            fcntl.LOCK_EX | fcntl.LOCK_NB,
                        )
                        break
                    except (IOError, OSError):
                        if lockfile:
                            lockfile.close()
                            lockfile = None

                        if time.time() - start_time > timeout:
                            raise TimeoutError(
                                "Failed to acquire lock on {} within {}s"
                                .format(lockfile_path, timeout)
                            )

                        elapsed = time.time() - start_time
                        wait_time = min(
                            0.01 * (2 ** min(elapsed / 0.1, 5)),
                            0.5,
                        )
                        time.sleep(wait_time)
            
            yield
            
        finally:
            if lockfile:
                try:
                    fcntl.flock(lockfile.fileno(), fcntl.LOCK_UN)
                    lockfile.close()
                except Exception:
                    pass


def get_shared_lib_extension() -> str:
    """Get platform-specific shared library extension.
    
    Returns:
        '.dll' on Windows, '.so' on Linux and mac
    """
    if sys.platform == 'win32':
        return '.dll'
    else:
        return '.so'


def get_executable_extension() -> str:
    """Get platform-specific executable extension.
    
    Returns:
        '.exe' on Windows, '' on Linux and mac
    """
    if sys.platform == 'win32':
        return '.exe'
    else:
        return ''


def get_static_lib_extension() -> str:
    """Get platform-specific static library extension."""
    if sys.platform == 'win32':
        return '.lib'
    return '.a'


def _get_linker_candidates() -> List[str]:
    """Get linker candidates based on availability.
    
    On Windows, only zig is supported — it targets windows-gnu
    which behaves consistently with Linux.

    Prefers the native ``zig.exe cc`` (faster) over ``python-zig cc``.
    """
    candidates = []

    if sys.platform == 'win32':
        # Windows: only zig is supported.
        zig_cc = _zig_tool_cmd('cc')
        if zig_cc:
            candidates.append(shlex.join(zig_cc))
    else:
        for linker in ['cc', 'clang', 'gcc']:
            if _which_cached(linker):
                candidates.append(linker)
        # zig as fallback on non-Windows
        zig_cc = _zig_tool_cmd('cc')
        if zig_cc:
            candidates.append(shlex.join(zig_cc))
    
    return candidates


def find_available_linker() -> str:
    """Find an available linker on the system.
    
    On Windows only zig is supported. On other platforms: cc, clang, gcc, python-zig cc.
    
    Returns:
        Linker command string
        
    Raises:
        RuntimeError: If no linker is found
    """
    candidates = _get_linker_candidates()
    if candidates:
        return candidates[0]
    
    if sys.platform == 'win32':
        raise RuntimeError(
            "No linker found. On Windows, zig is required.\n"
            "Install via pip: pip install ziglang"
        )
    raise RuntimeError(
        "No linker found. Please install one of: cc, gcc, clang, or zig.\n"
        "Tip: Install zig via pip: pip install ziglang"
    )


def get_default_linkers() -> List[str]:
    """Get list of linkers to try in order of preference.
    
    Returns:
        List of available linker command strings
    """
    candidates = _get_linker_candidates()
    return candidates if candidates else ['cc', 'clang', 'gcc']


def _get_archiver_candidates() -> List[str]:
    """Get static archiver candidates based on availability."""
    candidates = []

    if sys.platform == 'win32':
        zig_ar = _zig_tool_cmd('ar')
        if zig_ar:
            candidates.append(shlex.join(zig_ar))
        if _which_cached('llvm-ar'):
            candidates.append('llvm-ar')
    else:
        for archiver in ['llvm-ar', 'ar']:
            if _which_cached(archiver):
                candidates.append(archiver)
        zig_ar = _zig_tool_cmd('ar')
        if zig_ar:
            candidates.append(shlex.join(zig_ar))

    return candidates


def find_available_archiver() -> str:
    """Find an available static library archiver."""
    candidates = _get_archiver_candidates()
    if candidates:
        return candidates[0]
    if sys.platform == 'win32':
        raise RuntimeError(
            "No archiver found. On Windows, zig or llvm-ar is required.\n"
            "Tip: Install zig via pip: pip install ziglang"
        )
    raise RuntimeError(
        "No archiver found. Please install one of: llvm-ar, ar, or zig.\n"
        "Tip: Install zig via pip: pip install ziglang"
    )


def get_default_archivers() -> List[str]:
    """Get list of available archivers to try in order."""
    candidates = _get_archiver_candidates()
    return candidates if candidates else ['llvm-ar', 'ar']


def get_link_flags(link_libraries: Optional[List[str]] = None) -> List[str]:
    """Get link flags.

    By default, this reads link libraries from the unified registry.
    Callers may optionally pass an explicit list to avoid relying on global
    registry state.

    Args:
        link_libraries: Optional list of library names/paths.

    Returns:
        List of linker flags including -l options and direct library paths
    """
    if link_libraries is None:
        from ..registry import get_unified_registry
        libs = get_unified_registry().get_link_libraries()
    else:
        libs = link_libraries

    lib_flags: List[str] = []

    for lib in libs:
        if sys.platform == 'win32' and lib in {'c', 'm'}:
            continue

        # On Windows many paths come in with backslashes and are often relative
        # (e.g. "build\\...\\foo.dll"). If we incorrectly treat these as bare
        # library names and add `-l`, zig/clang will try to search for a system
        # library literally named "build\\...\\foo.dll" and fail.
        is_path_like = os.path.isabs(lib) or ('/' in lib) or (os.sep in lib)
        has_lib_ext = os.path.splitext(lib)[1].lower() in {'.a', '.so', '.dll', '.lib'}

        if is_path_like or has_lib_ext:
            # Library file path (absolute or relative) - pass directly to linker.
            # On Windows, prefer the import library (`.lib`) when a `.dll` path
            # is provided, because the COFF linker resolves symbols via the
            # import library at link time.
            if sys.platform == 'win32' and lib.lower().endswith('.dll'):
                implib = os.path.splitext(lib)[0] + '.lib'
                if os.path.exists(implib):
                    lib_flags.append(implib)
                else:
                    lib_flags.append(lib)
            else:
                lib_flags.append(lib)
        else:
            # Library name - use -l flag
            lib_flags.append(f'-l{lib}')



    # Add --no-as-needed to ensure all libraries are linked
    # This is critical for libraries like libgcc_s that provide
    # soft-float support functions (e.g., for f16/bf16/f128)
    if lib_flags and sys.platform not in ('win32', 'darwin'):
        lib_flags = ['-Wl,--no-as-needed'] + lib_flags

    return lib_flags


def get_platform_link_flags(shared: bool = False, linker: str = 'gcc') -> List[str]:
    """Get platform-specific link flags
    
    Args:
        shared: True for shared library, False for executable
        linker: Linker being used (affects flag format)
    
    Returns:
        List of platform-specific flags
    """
    is_zig = 'zig' in linker
    
    if sys.platform == 'win32':
        # Windows: only zig is supported (targets x86_64-windows-gnu).
        # --export-all-symbols makes all functions visible to ctypes.
        flags = ['-target', 'x86_64-windows-gnu']
        if shared:
            flags += ['-shared', '-Wl,--export-all-symbols']
        return flags
    elif sys.platform == 'darwin':
        # Explicitly specify architecture to avoid x86_64/arm64 mismatch issues
        import platform
        arch = platform.machine()
        arch_flag = ['-arch', arch] if arch in ('arm64', 'x86_64') and not is_zig else []
        if shared:
            return arch_flag + ['-shared', '-undefined', 'dynamic_lookup']
        else:
            return arch_flag
    else:  # Linux
        if shared:
            # `-Bsymbolic-functions` makes intra-DSO function calls resolve to
            # the local definition rather than walking the global symbol scope.
            # Without this, any @compile function whose name collides with a
            # libc symbol (e.g. `advance`, `index`, `div`, ...) gets silently
            # interposed at runtime: the .so's own call site goes through the
            # PLT and the dynamic linker hands back the libc version with a
            # totally unrelated signature, causing immediate SIGSEGV the first
            # time it's invoked from within the .so. `--export-dynamic` (kept
            # below) still ensures ctypes/dlsym can reach these symbols from
            # outside the .so.
            common = ['-shared', '-fPIC', '-Wl,-Bsymbolic-functions']
            if is_zig:
                return common
            else:
                return common + [
                    '-Wl,--export-dynamic',
                    '-Wl,--allow-shlib-undefined',
                    '-Wl,--unresolved-symbols=ignore-all',
                ]
        else:
            return []






def _win32_dll_usable(output_file: str) -> bool:
    """Return whether a DLL and both required link sidecars exist."""
    base = os.path.splitext(output_file)[0]
    return (
        os.path.exists(output_file)
        and os.path.exists(base + '.exports.def')
        and os.path.exists(base + '.lib')
    )


def _win32_dll_uptodate(output_file: str, obj_files: List[str]) -> bool:
    if not _win32_dll_usable(output_file):
        return False
    # Import libraries describe exports, not implementation bytes. A linker
    # can retain an unchanged import table across a newer object/DLL build.
    # Its timestamp must not trigger replacement of an already mapped DLL.
    artifact_mtime = os.path.getmtime(output_file)
    return all(
        artifact_mtime >= os.path.getmtime(obj)
        for obj in obj_files
        if os.path.exists(obj)
    )


def _pin_win32_dll_implib(link_cmd: List[str], output_file: str) -> List[str]:
    """Pin the import library path of a win32 DLL link.

    zig derives the import library name from one of the input files when
    source files (e.g. ``.S``) appear on the link line, so
    ``<output>.lib`` may never be written.  Both the freshness check in
    ``BuildCache.check_so_needs_relink`` and downstream links rely on that
    exact path; without it a DLL looks permanently stale and every
    follow-up call tries to relink it, which fails on Windows once the
    DLL is loaded in the process (loaded images are locked).
    """
    implib = os.path.splitext(os.path.abspath(output_file))[0] + '.lib'
    flag = f'-Wl,-implib,{implib}'
    if flag in link_cmd:
        return link_cmd
    try:
        out_idx = link_cmd.index('-o')
    except ValueError:
        return [*link_cmd, flag]
    return [*link_cmd[:out_idx], flag, *link_cmd[out_idx:]]



def _write_exports_def(def_file: str, dll_name: str, obj_files: List[str],
                       *, prefixes=()) -> bool:
    """Write a Windows `.def` file exporting global symbols from `obj_files`.

    We pass the generated `.def` as a regular linker input file. This is
    accepted by zig on windows-gnu, and it ensures the DLL export table (and the
    resulting import library) contains the symbols needed by downstream links.

    Uses pure-Python COFF parsing instead of ``llvm-nm`` subprocess calls,
    which saves ~0.1-0.4 s per object file on Windows.

    Returns True if a file was written and should be passed to the linker.
    """
    if sys.platform != 'win32':
        return False

    # Fast path: if the .def file already exists and is newer than all .o files,
    # skip re-scanning the object files.
    if os.path.exists(def_file):
        def_mtime = os.path.getmtime(def_file)
        all_uptodate = True
        for obj in obj_files:
            if obj and os.path.exists(obj):
                if os.path.getmtime(obj) > def_mtime:
                    all_uptodate = False
                    break
        if all_uptodate:
            return True

    exports = {}
    for obj in obj_files:
        if not obj:
            continue
        low = obj.lower()
        if not (low.endswith('.o') or low.endswith('.obj')):
            continue
        exports.update(_read_coff_exports(obj))

    if prefixes:
        exports = {name: data for name, data in exports.items() if name.startswith(prefixes)}

    if not exports:
        return False

    try:
        os.makedirs(os.path.dirname(def_file) or '.', exist_ok=True)
        with open(def_file, 'w', encoding='utf-8', newline='\n') as f:
            f.write(f'LIBRARY "{dll_name}"\n')
            f.write('EXPORTS\n')
            for sym, data in sorted(exports.items()):
                suffix = ' DATA' if data else ''
                f.write(f'    {sym}{suffix}\n')
        return True
    except Exception:
        return False



def _dlltool_cmd() -> Optional[List[str]]:
    dlltool = _which_cached('llvm-dlltool')
    if dlltool:
        return [dlltool]
    return _zig_tool_cmd('dlltool')


def _run_dlltool_implib(
    def_file: str,
    dll_name: str,
    implib_path: str,
) -> bool:
    """Generate an import library while preserving weak export names."""
    command = _dlltool_cmd()
    if not command:
        return False
    try:
        subprocess.run(
            command + [
                '-d', def_file,
                '-l', implib_path,
                '-m', 'i386:x86-64',
            ],
            check=True,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return os.path.exists(implib_path)


def _generate_stub_implib(obj_file: str, dll_name: str, implib_path: str) -> bool:
    """Generate a stub import library (`.lib`) from an object file's exports.

    On Windows, DLL linking requires all referenced symbols to be resolved at
    link time. When two DLLs have circular dependencies (A imports from B and B
    imports from A), neither can be linked first. We break this deadlock by
    generating *stub* import libraries from `.o` files: the `.def` describes
    what the eventual DLL will export, and `dlltool` creates a minimal `.lib`
    that satisfies the linker without needing the actual `.dll`.

    The `.def` file is now generated via pure-Python COFF parsing (no
    ``llvm-nm`` subprocess), saving ~0.1-0.4 s per call.

    Returns True if a usable `.lib` was generated.
    """
    if sys.platform != 'win32':
        return False

    # Fast path: if .lib already exists and is newer than .o, skip.
    if os.path.exists(implib_path) and os.path.exists(obj_file):
        if os.path.getmtime(implib_path) >= os.path.getmtime(obj_file):
            return True

    # Generate .def file using pure-Python COFF parsing (no subprocess)
    def_file = os.path.splitext(implib_path)[0] + '.exports.def'
    if not _write_exports_def(def_file, dll_name, [obj_file]):
        return False

    return _run_dlltool_implib(def_file, dll_name, implib_path)


def build_link_command(


    obj_files: List[str],
    output_file: str,
    shared: bool = False,
    linker: str = 'gcc',
    link_objects: Optional[List[str]] = None,
    link_libraries: Optional[List[str]] = None,
    extra_flags: Optional[List[str]] = None,
    ordered_inputs: Sequence[str] = (),
) -> List[str]:
    """Build linker command.

    Args:
        obj_files: List of object file paths
        output_file: Output file path (.so/.dll or executable)
        shared: True for shared library, False for executable
        linker: Linker command (e.g., 'gcc', 'clang', 'python-zig cc')
        link_objects: Optional extra object files to link (defaults to registry)
        link_libraries: Optional link libraries to use (defaults to registry)
        ordered_inputs: Driver arguments inserted verbatim before SDK objects.
            Supply absolute paths for any files. Archive policy and repeated
            arguments are preserved.

    Returns:
        Link command as list of arguments
    """
    from ..registry import get_unified_registry

    # Split linker command (handles 'python-zig cc' etc.)
    linker_cmd = shlex.split(linker)

    platform_flags = get_platform_link_flags(shared, linker=linker)
    lib_flags = get_link_flags(link_libraries)

    # Include link objects from registry (from cimport compiled sources)
    if link_objects is None:
        link_objects = get_unified_registry().get_link_objects()
    all_obj_files = list(obj_files) + list(link_objects)

    # python-zig changes its working directory internally, so relative paths
    # break.  Normalise everything to absolute paths for robustness.
    all_obj_files = [os.path.abspath(p) for p in all_obj_files]
    output_file = os.path.abspath(output_file)

    # Static archives normally contribute only objects that resolve an
    # undefined symbol.  When linking a shared library (e.g. the
    # process-global extern-objects bundle), force-load them so all of
    # their symbols become available to the dynamic loader
    # (linklibrary('.a') semantics).  Executable links keep normal archive
    # semantics: referenced members are pulled on demand.
    if shared:
        wrapped_objs: List[str] = []
        for p in all_obj_files:
            if os.path.splitext(p)[1].lower() in ('.a', '.lib'):
                if sys.platform == 'darwin':
                    wrapped_objs.append(f'-Wl,-force_load,{p}')
                else:
                    wrapped_objs.extend(
                        ['-Wl,--whole-archive', p, '-Wl,--no-whole-archive'])
            else:
                wrapped_objs.append(p)
        all_obj_files = wrapped_objs




    # Also normalise library paths (entries that are file paths, not -l flags)

    lib_flags = [
        os.path.abspath(f) if not f.startswith('-') and (os.path.isabs(f) or os.sep in f or '/' in f) else f
        for f in lib_flags
    ]

    command = (linker_cmd + platform_flags + list(ordered_inputs) + all_obj_files
               + ['-o', output_file] + lib_flags)
    if extra_flags:
        command.extend(extra_flags)
    return command


def try_link_with_linkers(
    obj_files: List[str],
    output_file: str,
    shared: bool = False,
    linkers: Optional[List[str]] = None,
    link_objects: Optional[List[str]] = None,
    link_libraries: Optional[List[str]] = None,
    extra_flags: Optional[List[str]] = None,
    ordered_inputs: Sequence[str] = (),
) -> str:
    """Try linking with multiple linkers.

    Returns:
        Path to linked file
    """
    if linkers is None:
        linkers = get_default_linkers()

    errors = []
    for linker in linkers:
        # Check if linker executable is available
        # For 'python-zig cc', check 'python-zig'; for 'gcc', check 'gcc'
        linker_exe = shlex.split(linker)[0]
        if not _which_cached(linker_exe):
            errors.append(f"{linker}: not found")
            continue


        link_cmd: List[str] = []
        try:
            link_cmd = build_link_command(

                obj_files,
                output_file,
                shared=shared,
                linker=linker,
                link_objects=link_objects,
                link_libraries=link_libraries,
                extra_flags=extra_flags,
                ordered_inputs=ordered_inputs,
            )




            # On Windows, force an explicit exports list via a `.def` file.
            # Passing the `.def` as an input file works with zig (windows-gnu)
            # and avoids MSVC-style `/DEF:` flags.
            def_file = None
            is_windows_dll = sys.platform == 'win32' and shared and output_file.lower().endswith('.dll')
            is_windows_extension = (sys.platform == 'win32' and shared
                                    and output_file.lower().endswith('.pyd'))
            if is_windows_dll or is_windows_extension:
                if is_windows_dll:
                    link_cmd = _pin_win32_dll_implib(link_cmd, output_file)
                prefixes = (('PyInit_', 'pythoc_pyadapter_', 'pythoc_storage_address_')
                            if is_windows_extension else ())
                try:
                    out_idx = link_cmd.index('-o')
                    obj_candidates = [a for a in link_cmd[:out_idx] if a.lower().endswith(('.o', '.obj'))]
                    candidate = os.path.splitext(os.path.abspath(output_file))[0] + '.exports.def'
                    if _write_exports_def(candidate, os.path.basename(output_file),
                                          obj_candidates, prefixes=prefixes):
                        def_file = candidate
                        if def_file not in link_cmd:
                            link_cmd.insert(out_idx, def_file)
                except Exception:
                    pass

            # Use stdin=DEVNULL to prevent subprocess from waiting for input
            # This is critical on Windows, especially in ProcessPoolExecutor workers
            subprocess.run(

                link_cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=180,
                stdin=subprocess.DEVNULL,
            )
            if def_file is not None and is_windows_dll:
                implib = (
                    os.path.splitext(os.path.abspath(output_file))[0]
                    + '.lib'
                )
                if not _run_dlltool_implib(
                    def_file,
                    os.path.basename(output_file),
                    implib,
                ):
                    raise RuntimeError(
                        'failed to generate import library for {}'.format(
                            output_file
                        )
                    )
            return output_file

        except subprocess.TimeoutExpired:
            errors.append(f"{linker}: timed out after 180s")
        except subprocess.CalledProcessError as e:
            msg = (e.stdout or '') + ("\n" if e.stdout else '') + (e.stderr or '')
            # Include the command for debugging; this is especially helpful on Windows
            # where library resolution can be sensitive to path/extension details.
            cmd_str = ' '.join(link_cmd) if link_cmd else '<link_cmd unavailable>'
            errors.append(f"{linker}: {msg.strip()}\nCMD: {cmd_str}")



    # All linkers failed
    file_type = "shared library" if shared else "executable"
    raise RuntimeError(
        f"Failed to link {file_type} with all linkers ({', '.join(linkers)}):\n" +
        "\n".join(errors)
    )


def link_files(
    obj_files: List[str],
    output_file: str,
    shared: bool = False,
    linker: Optional[str] = None,
    link_objects: Optional[List[str]] = None,
    link_libraries: Optional[List[str]] = None,
    lock_policy: str = 'internal',
    extra_flags: Optional[List[str]] = None,
    ordered_inputs: Sequence[str] = (),
) -> str:
    """Link object files to executable or shared library
    
    Args:
        obj_files: List of object file paths
        output_file: Output file path
        shared: True for shared library, False for executable
        linker: Linker to use (default: auto-detect, tries multiple)
    
    Returns:
        Path to linked file
    
    Raises:
        RuntimeError: If linking fails
    """
    # Ensure output directory exists
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    if lock_policy not in ('internal', 'external'):
        raise ValueError(f"Unknown lock_policy: {lock_policy}")

    with ExitStack() as stack:
        if lock_policy == 'internal':
            # Use file lock to prevent concurrent linking of the same output file.
            # This is critical when running parallel tests that import the same modules.
            stack.enter_context(file_lock(output_file + '.lock'))
            # Also acquire locks for all input .o files to ensure they are fully written.
            # This prevents "file truncated" errors when another process is still writing.
            for obj_file in sorted(obj_files):
                stack.enter_context(file_lock(obj_file + '.lock'))

        # Check if output file already exists and is up-to-date.
        #
        # IMPORTANT (Windows): for DLLs we also require the sidecar export
        # definition + import library to exist; otherwise we must relink to
        # get a usable export table and `.lib`.
        if not ordered_inputs and os.path.exists(output_file):
            output_mtime = os.path.getmtime(output_file)
            obj_mtimes = [os.path.getmtime(obj) for obj in obj_files if os.path.exists(obj)]
            if obj_mtimes and all(output_mtime >= mtime for mtime in obj_mtimes):
                if sys.platform == 'win32' and shared and output_file.lower().endswith('.dll'):
                    if _win32_dll_uptodate(output_file, obj_files):
                        return output_file
                elif shared and shared_link_schema_stale(output_file):
                    # Output predates the current shared-link schema
                    # (e.g. still has registry link objects statically
                    # linked in); relink it once.
                    pass
                else:
                    # Output is up-to-date, skip linking
                    return output_file

        # If specific linker requested, try it first then fallback
        if linker:
            linkers = [linker] + [l for l in get_default_linkers() if l != linker]
        else:
            linkers = get_default_linkers()

        try:
            result = try_link_with_linkers(
                obj_files,
                output_file,
                shared=shared,
                linkers=linkers,
                link_objects=link_objects,
                link_libraries=link_libraries,
                extra_flags=extra_flags,
                ordered_inputs=ordered_inputs,
            )
        except RuntimeError:
            if (
                not ordered_inputs
                and sys.platform == 'win32'
                and shared
                and output_file.lower().endswith('.dll')
                and _win32_dll_uptodate(output_file, obj_files)
            ):
                return output_file
            raise
        if shared:
            write_link_schema_stamp(output_file)
        return result


_extern_objects_lock = threading.Lock()
_loaded_extern_object_paths: Set[str] = set()
# Keep the dlopen handles alive for the process lifetime (path -> handle).
_extern_object_bundles: Dict[str, object] = {}


def dlopen_global(path: str):
    """dlopen a shared library into the process-global symbol namespace.

    Symbols become visible to subsequently loaded JIT group libraries
    (``-undefined dynamic_lookup`` / ``--unresolved-symbols=ignore-all``)
    and to ``ctypes.CDLL(None)`` lookups.

    On macOS, ctypes.CDLL forces RTLD_NOW even when RTLD_LAZY is requested,
    so call libc dlopen directly (mirrors
    MultiSOExecutor._load_library_macos_lazy).

    Returns an opaque handle; the caller must keep it alive for the process
    lifetime.
    """
    if sys.platform == 'darwin':
        libc = ctypes.CDLL(None)
        libc.dlopen.argtypes = [ctypes.c_char_p, ctypes.c_int]
        libc.dlopen.restype = ctypes.c_void_p
        libc.dlerror.argtypes = []
        libc.dlerror.restype = ctypes.c_char_p
        RTLD_LAZY = 0x1
        RTLD_GLOBAL = 0x8
        handle = libc.dlopen(os.fsencode(path), RTLD_LAZY | RTLD_GLOBAL)
        if not handle:
            error = libc.dlerror()
            msg = error.decode('utf-8') if error else 'unknown error'
            raise OSError(f"dlopen failed for {path}: {msg}")
        return handle
    if sys.platform == 'win32':
        return ctypes.CDLL(path)
    return ctypes.CDLL(path, mode=os.RTLD_LAZY | os.RTLD_GLOBAL)


def _bare_library_candidates(name: str) -> List[str]:
    """Candidate dlopen names for a bare library name like 'm'."""
    candidates = []
    try:
        from ctypes.util import find_library
        found = find_library(name)
        if found:
            candidates.append(found)
    except Exception:
        pass
    if sys.platform == 'win32':
        candidates.append(f'{name}.dll')
    elif sys.platform == 'darwin':
        candidates.append(f'lib{name}.dylib')
    else:
        candidates.append(f'lib{name}.so')
    return candidates


_linklibrary_lock = threading.Lock()
# Keep linklibrary dlopen handles alive for the process lifetime.
_linklibrary_handles: Dict[str, object] = {}


def linklibrary(path: str) -> str:
    """Load a library into the current process and register it for linking.

    Shared libraries (``.so``/``.dylib``/``.dll``, or a bare library name
    like ``'m'``) are dlopen'ed with RTLD_GLOBAL so JIT-compiled code and
    Python-side ``@extern`` calls resolve their symbols immediately, and
    registered with the compile session so AOT builds
    (``compile_to_executable`` / ``compile_to_dynamic_library``) link
    against them.  Static archives (``.a``/``.lib``) cannot be dlopen'ed;
    they are registered as link objects instead, so JIT code resolves their
    symbols through the process-global extern-objects bundle and AOT
    artifacts link them directly.

    LLVM bitcode (``.bc``/``.ll``) is rejected: pythoc has no bitcode
    linking support (no linkllvm equivalent); compile it to a shared
    library or static archive first.

    Returns the resolved library path (or the bare name that was loaded).
    """
    from ..registry import get_unified_registry

    ext = os.path.splitext(path)[1].lower()
    if ext in ('.bc', '.ll'):
        raise ValueError(
            f"linklibrary() does not accept LLVM bitcode ('{path}'): "
            "bitcode linking is not supported by pythoc; compile it to a "
            "shared library or static archive first"
        )

    registry = get_unified_registry()

    if ext in ('.a', '.lib'):
        archive = os.path.abspath(path)
        if not os.path.exists(archive):
            raise FileNotFoundError(f"Static library not found: {path}")
        registry.add_link_object(archive)
        return archive

    is_bare_name = (
        not os.path.isabs(path)
        and os.sep not in path and '/' not in path
        and not os.path.exists(path)
    )
    if is_bare_name:
        registry.add_link_library(path)
        candidates = _bare_library_candidates(path)
        key = f'name:{path}'
    else:
        resolved = os.path.abspath(path)
        if not os.path.exists(resolved):
            raise FileNotFoundError(f"Shared library not found: {path}")
        registry.add_link_library(resolved)
        candidates = [resolved]
        key = resolved

    with _linklibrary_lock:
        if key in _linklibrary_handles:
            return path
        errors = []
        for candidate in candidates:
            try:
                _linklibrary_handles[key] = dlopen_global(candidate)
                return path
            except OSError as e:
                errors.append(str(e))
    raise OSError(
        f"linklibrary() failed to load '{path}': " + '; '.join(errors))


def ensure_link_objects_loaded() -> Optional[str]:
    """Link registry link objects into one shared bundle and load it.

    On POSIX, JIT group .so files do not statically link registry link
    objects (cimport ``compile_sources`` products).  Statically linking
    them gave every group .so a private copy of each extern global's
    storage (on macOS the two-level namespace binds intra-image references
    to the local copy), so compiled code and ``ctypes.CDLL(None)`` access
    could observe different copies.  Instead the objects are linked once
    per process into a bundle shared library that is dlopen'ed
    RTLD_GLOBAL before any group .so that may reference their symbols;
    group .so files resolve those symbols from the process-global
    namespace at load time (``-undefined dynamic_lookup`` on macOS,
    ``--unresolved-symbols=ignore-all`` on Linux).

    Each object path is linked into exactly one bundle per process;
    objects registered later go into a new, additional bundle.  An object
    recompiled in place after being loaded stays stale, matching the
    existing no-reload semantics of group .so files.

    Returns the bundle path when a new bundle was loaded, else None.
    On Windows this is a no-op: PE requires symbols resolved at link
    time, so group DLLs keep statically linking the objects.
    """
    if sys.platform == 'win32':
        return None

    from ..registry import get_unified_registry
    objects = [
        os.path.abspath(p)
        for p in get_unified_registry().get_link_objects()
        if os.path.exists(p)
    ]
    if not objects:
        return None

    with _extern_objects_lock:
        new_objects = [p for p in objects if p not in _loaded_extern_object_paths]
        if not new_objects:
            return None

        digest = hashlib.sha256(
            '\n'.join(sorted(new_objects)).encode('utf-8')
        ).hexdigest()[:16]
        bundle = os.path.join(
            config.build_dir, 'cimport',
            f'_link_objects_{digest}{get_shared_lib_extension()}',
        )
        link_files(new_objects, bundle, shared=True, link_objects=[])

        abs_bundle = os.path.abspath(bundle)
        handle = dlopen_global(abs_bundle)

        _extern_object_bundles[abs_bundle] = handle
        _loaded_extern_object_paths.update(new_objects)
        return bundle


def build_archive_command(obj_files: List[str], output_file: str,
                          archiver: str = 'ar') -> List[str]:
    """Build a static library archive command."""
    archiver_cmd = shlex.split(archiver)
    all_obj_files = [os.path.abspath(p) for p in obj_files]
    return archiver_cmd + ['rcs', os.path.abspath(output_file)] + all_obj_files


def try_archive_with_archivers(
    obj_files: List[str],
    output_file: str,
    archivers: Optional[List[str]] = None,
) -> str:
    """Try creating a static archive with multiple archivers."""
    if archivers is None:
        archivers = get_default_archivers()

    errors = []
    for archiver in archivers:
        archiver_exe = shlex.split(archiver)[0]
        if not _which_cached(archiver_exe):
            errors.append(f"{archiver}: not found")
            continue

        archive_cmd: List[str] = []
        tmp_output = output_file + '.tmp.' + str(os.getpid())
        try:
            if os.path.exists(tmp_output):
                os.remove(tmp_output)
            archive_cmd = build_archive_command(obj_files, tmp_output, archiver)
            subprocess.run(
                archive_cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
                stdin=subprocess.DEVNULL,
            )
            os.replace(tmp_output, output_file)
            return output_file
        except subprocess.TimeoutExpired:
            errors.append(f"{archiver}: timed out after 120s")
        except subprocess.CalledProcessError as e:
            msg = (e.stdout or '') + ("\n" if e.stdout else '') + (e.stderr or '')
            cmd_str = ' '.join(archive_cmd) if archive_cmd else '<archive_cmd unavailable>'
            errors.append(f"{archiver}: {msg.strip()}\nCMD: {cmd_str}")
        finally:
            if os.path.exists(tmp_output):
                try:
                    os.remove(tmp_output)
                except OSError:
                    pass

    raise RuntimeError(
        f"Failed to create static library with all archivers ({', '.join(archivers)}):\n" +
        "\n".join(errors)
    )


def archive_files(
    obj_files: List[str],
    output_file: str,
    archiver: Optional[str] = None,
    lock_policy: str = 'internal',
) -> str:
    """Archive object files into a static library."""
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    if lock_policy not in ('internal', 'external'):
        raise ValueError(f"Unknown lock_policy: {lock_policy}")

    with ExitStack() as stack:
        if lock_policy == 'internal':
            stack.enter_context(file_lock(output_file + '.lock'))
            for obj_file in sorted(obj_files):
                stack.enter_context(file_lock(obj_file + '.lock'))

        if os.path.exists(output_file):
            output_mtime = os.path.getmtime(output_file)
            obj_mtimes = [
                os.path.getmtime(obj) for obj in obj_files
                if os.path.exists(obj)
            ]
            if obj_mtimes and all(output_mtime >= mtime for mtime in obj_mtimes):
                return output_file

        if archiver:
            archivers = [archiver] + [a for a in get_default_archivers() if a != archiver]
        else:
            archivers = get_default_archivers()

        return try_archive_with_archivers(obj_files, output_file, archivers)
