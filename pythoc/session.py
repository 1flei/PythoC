"""Compile session container.

A CompileSession holds the shared mutable state of one compilation
session: the effect configuration, the forward reference namespace,
the build-layer singletons (output manager, dependency tracker,
multi-SO executor), and the unified registry of mutable compilation
artifacts.

There is no implicit default session.  A session must be created and
activated explicitly -- either via ``pythoc.init()`` (once per process
entry point) or via ``with CompileSession():``.  Code that needs the
active session resolves it through ``CompileSession.current()``, which
raises RuntimeError when no session is active.

Activation is tracked with a ContextVar (not threading.local) so the
active session propagates through ``contextvars.copy_context()``, which
the build scheduler uses when submitting worker tasks. ``pythoc.init()``
also publishes that session for threads that did not copy the context.

This module is intentionally dependency-free so that any pythoc module
can import it without creating import cycles.  Fields are plain Optional
attributes; owning modules attach their singletons to the active
session when they create them.
"""

import threading
import weakref
from contextvars import ContextVar, Token
from typing import Any, Optional


__all__ = ["CompileSession"]


NO_ACTIVE_SESSION_MSG = (
    "no active compile session: call pythoc.init() once at the process "
    "entry point, or run inside 'with CompileSession():'"
)


class CompileSession:
    """Shared mutable state for one compilation session."""

    def __init__(self) -> None:
        # pythoc.effect.Effect instance; lazily created and attached by
        # the effect proxy on first access.
        self.effects: Optional[Any] = None
        # pythoc.build.output_manager.OutputManager instance; attached by
        # build.output_manager.get_output_manager() on first access.
        self.output_manager: Optional[Any] = None
        # pythoc.build.deps.DependencyTracker instance; attached by
        # build.deps.get_dependency_tracker() on first access.
        self.dependency_tracker: Optional[Any] = None
        # pythoc.native_executor.MultiSOExecutor instance; attached by
        # native_executor.get_multi_so_executor() on first access.
        self.multi_so_executor: Optional[Any] = None
        # Per-session unified registry for mutable compilation artifacts
        # (structs, compilers, source files, link libraries/objects).
        # The process-level frozen builtin entity table is shared and
        # lives in pythoc.registry itself.
        from .registry import UnifiedCompilationRegistry
        self.registry: Any = UnifiedCompilationRegistry()
        # pythoc.forward_ref.ForwardRefNamespace instance; created here via
        # a local import to keep this module import-cycle-free.
        from .forward_ref import ForwardRefNamespace
        self.forward_refs: ForwardRefNamespace = ForwardRefNamespace()
        from .type_graph import TypeGraph
        self.type_graph = TypeGraph()
        # Factory results containing compiled wrappers belong to this session.
        self.meta_factory_cache = weakref.WeakKeyDictionary()
        self.source_only_definitions: set[tuple[str, str]] = set()

    def is_source_only(self, definition: Any, member: Optional[str] = None) -> bool:
        if not self.source_only_definitions:
            return False
        name = getattr(definition, '__qualname__', None)
        if member is not None:
            name = f'{name}.{member}'
        return (getattr(definition, '__module__', None), name) in self.source_only_definitions

    @classmethod
    def current(cls) -> 'CompileSession':
        """Return the session active in the current context.

        A context-local session wins. Otherwise the session installed by
        ``pythoc.init()`` is visible to every thread in the process.

        Raises:
            RuntimeError: If no session is active.  Activate one with
                ``pythoc.init()`` or ``with CompileSession():``.
        """
        session = _current_session.get()
        if session is not None:
            return session
        # init() is process-wide for other threads. An empty context on the
        # thread that called init() stays empty (ContextVar semantics).
        if (
            _process_session is not None
            and threading.get_ident() != _process_owner
        ):
            return _process_session
        raise RuntimeError(NO_ACTIVE_SESSION_MSG)

    @classmethod
    def active(cls) -> Optional['CompileSession']:
        """Return the active session, or None when no session is active."""
        return _current_session.get()

    def activate(self) -> Token:
        """Make this the active session; returns a token for deactivate()."""
        return _current_session.set(self)

    def deactivate(self, token: Token) -> None:
        """Restore the session that was active before the matching activate()."""
        _current_session.reset(token)

    def __enter__(self) -> 'CompileSession':
        _session_enter_tokens.set(
            _session_enter_tokens.get() + ((self, self.activate()),))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        tokens = _session_enter_tokens.get()
        session, token = tokens[-1]
        if session is not self:
            raise RuntimeError('Compile sessions must exit in reverse entry order')
        self.deactivate(token)
        _session_enter_tokens.set(tokens[:-1])
        return False


_current_session: ContextVar[Optional[CompileSession]] = ContextVar(
    'pythoc_current_session', default=None,
)
_session_enter_tokens: ContextVar[tuple] = ContextVar(
    'pythoc_session_enter_tokens', default=(),
)
_process_session: Optional[CompileSession] = None
_process_owner: Optional[int] = None
_process_session_lock = threading.Lock()


def install_process_session(session: CompileSession) -> None:
    """Publish the first init() session to other threads."""
    global _process_session, _process_owner
    with _process_session_lock:
        if _process_session is None:
            _process_session = session
            _process_owner = threading.get_ident()
