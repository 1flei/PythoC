"""Annotation evaluation and definition-scoped PythoC type binding."""

import ast
from collections import ChainMap
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
import inspect
import keyword
import symtable
import sys
from types import CodeType
from typing import Any, Optional

from llvmlite import ir

from .logger import logger
from .source import anchor_generated_ast, copy_ast_location


@dataclass(eq=False)
class _TypeScope:
    """One lexical activation, retaining a frame only for pending local names."""

    code: object
    local_names: frozenset
    declarations: dict = field(default_factory=dict)
    pending: set = field(default_factory=set)
    frame: object = None

    def lookup(self, name):
        if name in self.declarations:
            return self.declarations[name]
        if self.frame is not None:
            return self.frame.f_locals.get(name, _MISSING)
        return _MISSING

    def define(self, name, value):
        self.declarations[name] = value
        self.pending.discard(name)
        if not self.pending:
            self.release()

    def release(self):
        if self.frame is not None:
            from .session import CompileSession
            CompileSession.current().type_graph.type_scopes.pop(id(self.frame), None)
            self.frame = None

    def finish(self):
        values = {name: self.lookup(name) for name in self.pending}
        if all(value is not _MISSING for value in values.values()):
            self.declarations.update(values)
            self.pending.clear()
            self.release()

    def contains(self, code):
        pending = list(self.code.co_consts)
        while pending:
            constant = pending.pop()
            if constant is code:
                return True
            if isinstance(constant, CodeType):
                pending.extend(constant.co_consts)
        return False


@dataclass(eq=False)
class TypeReference:
    """A scoped expression; evaluation and frozen bindings live in TypeGraph."""

    expression: str
    namespace: dict

    def __repr__(self):
        return f'TypeReference({self.expression!r})'

    def get_name(self):
        return self.expression

    def get_type_id(self, _visited=None):
        from .type_id import get_type_id
        return get_type_id(self)

    def get_llvm_type(self, module_context=None):
        return TypeResolver.resolve_type(self, freeze=True).get_llvm_type(module_context)

    def get_layout(self):
        return TypeResolver.resolve_type(self, freeze=True).get_layout()

    def get_ctypes_type(self):
        return TypeResolver.resolve_type(self, freeze=True).get_ctypes_type()



class _DependencySyntax(ast.NodeTransformer):
    def visit_Slice(self, node):
        # PythoC slices carry named items. Only the type expression is read;
        # the lower bound is a label, and the step is not evaluated.
        return (self.visit(node.upper) if node.upper is not None
                else ast.Constant(None))


_MISSING = object()


@lru_cache(maxsize=4096)
def _annotation_dependencies(expression):
    """Find inputs to a pure type-constructor expression."""
    tree = TypeResolver._dependency_tree(expression).body
    if not isinstance(tree, ast.Subscript):
        return None
    names, constructors = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            constructors.add(node.value.id)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if not node.value.isidentifier():
                return None
            names.add(node.value)
        elif not isinstance(node, (ast.Load, ast.Tuple, ast.Constant)):
            return None
    return tuple(sorted(names)), constructors


@lru_cache(maxsize=1)
def _pure_annotation_constructors():
    from .builtin_entities import array, const, ptr, static, struct

    return array, const, ptr, static, struct


class UnresolvedTypeName(NameError):
    """A required type name has no binding yet."""


@contextmanager
def report_type_errors(node, *, source=None):
    """Report type failures when a compiler operation requires the type."""
    with logger.at_node(node, source=source):
        try:
            yield
        except (SyntaxError, NameError, TypeError) as error:
            logger.error(error, node=node)


class TypeResolver:
    """Evaluate annotations and bind type references through one API."""

    def __init__(self, module_context=None, user_globals=None, visitor=None):
        """
        Initialize the type resolver.

        Args:
            module_context: Optional LLVM module context for struct types
            user_globals: Optional user global namespace for type alias resolution
            visitor: AST visitor for expression evaluation, created lazily
                when not provided
        """
        self.module_context = module_context
        self.user_globals = user_globals if user_globals is not None else {}
        self.visitor = visitor
        self._constexpr_visitor = None  # Lazy-created constexpr visitor
        self._annotations = {}

    def _get_constexpr_visitor(self):
        """Get or create a constexpr visitor for type evaluation.

        This visitor uses ConstexprBackend and can evaluate type expressions
        without LLVM context.
        """
        if self._constexpr_visitor is None:
            from .backend import ConstexprBackend
            from .ast_visitor import LLVMIRVisitor

            backend = ConstexprBackend(user_globals=self.user_globals)
            self._constexpr_visitor = LLVMIRVisitor(
                backend=backend,
                user_globals=self.user_globals
            )
        return self._constexpr_visitor

    def parse_annotation(self, annotation, *, defer_unresolved=False) -> Optional[Any]:
        """Evaluate an annotation, deferring it when dependencies are missing."""
        return self._parse_annotation(
            annotation, annotation, defer_unresolved=defer_unresolved)

    def _parse_annotation(self, annotation, node, *, defer_unresolved=False):
        inputs = None
        if (defer_unresolved and self.visitor is None
                and isinstance(annotation, (str, ast.AST))):
            expression = (ast.unparse(annotation)
                          if isinstance(annotation, ast.AST) else annotation)
            if TypeResolver._missing_expression_names(
                    expression, self.user_globals, registry=False):
                return TypeReference(expression, TypeResolver._reference_namespace(
                    expression, self.user_globals))
            inputs = self._annotation_inputs(expression)
            if inputs is not None:
                cached = self._annotations.get(expression)
                if cached is not None and all(a is b for a, b in zip(inputs, cached[0])):
                    return cached[1]
        if annotation is None:
            return None
        with logger.at_node(node):
            result = self._extract_type_from_valueref(
                self._evaluate_type_expression(annotation, node))
            result = TypeResolver.bind_type_references(result, self.user_globals)
        if inputs is not None:
            self._annotations[expression] = (inputs, result)
        return result

    def _annotation_inputs(self, expression):
        dependencies = _annotation_dependencies(expression)
        if dependencies is None:
            return None
        names, constructors = dependencies
        pure = _pure_annotation_constructors()
        inputs = []
        for name in names:
            value = self._lookup_name(self.user_globals, name, registry=False)
            if name in constructors:
                if not any(value is constructor for constructor in pure):
                    return None
            elif not isinstance(value, type) and type(value) is not int:
                return None
            inputs.append(value)
        return inputs

    def resolve_annotation(self, annotation, node, *, defer_unresolved=False):
        """Resolve an annotation at a compiler entry with a source node."""
        with report_type_errors(node):
            return self._parse_annotation(
                annotation, node, defer_unresolved=defer_unresolved)

    def resolve_type_value(self, value_ref, node):
        """Validate an evaluated type value without executing syntax."""
        with report_type_errors(node):
            return self._extract_type_from_valueref(value_ref)

    @staticmethod
    def annotation_expression(annotation):
        """Expose names in quoted annotations before binding or evaluation."""
        return TypeResolver._annotation_expression(annotation, annotation)

    @staticmethod
    def _annotation_expression(annotation, node):
        original = annotation
        while isinstance(annotation, str) or (
                isinstance(annotation, ast.Constant)
                and isinstance(annotation.value, str)):
            text = annotation if isinstance(annotation, str) else annotation.value
            annotation = ast.parse(text, mode="eval").body
        if annotation is not original:
            if isinstance(node, ast.AST):
                # Reparsed annotation text has no file coordinates of its own.
                for child in ast.walk(annotation):
                    copy_ast_location(child, node)
            else:
                location = logger.current_location()
                if location is not None:
                    anchor_generated_ast(annotation, location)
        return annotation

    def _evaluate_type_expression(self, annotation, node):
        """
        Evaluate type annotation AST, returning ValueRef(kind='python').

        Uses provided visitor if available (to access local type variables),
        otherwise uses constexpr visitor.

        Args:
            annotation: AST node, string, or Python value
            node: Source of the annotation

        Returns:
            ValueRef(kind='python', value=<type>)
        """
        text = annotation if isinstance(annotation, str) else None
        annotation = self._annotation_expression(annotation, node)
        if not isinstance(annotation, ast.AST):
            return self._wrap_as_python_value(annotation)

        # Use provided visitor (for local type variable access) or constexpr visitor
        # The visitor's visit_List will check is_constexpr() or element types
        # to decide whether to return Python list or pc_list
        visitor = self.visitor if self.visitor is not None else self._get_constexpr_visitor()
        if self.visitor is None:
            expression = ast.unparse(annotation) if text is None else text
            names = TypeResolver.expression_names(expression)
            namespace = TypeResolver._reference_namespace(expression, self.user_globals)
            namespace.update(TypeResolver._resolution_namespace(self.user_globals, names))
            namespace.type_binding_namespace = self.user_globals
            visitor.ctx.user_globals = namespace
        return visitor.visit_expression(annotation)

    def _wrap_as_python_value(self, value):
        """Wrap Python value as a canonical compile-time Python constant."""
        from .valueref import ValueRef, wrap_python_constant
        if isinstance(value, ValueRef):
            return value
        return wrap_python_constant(value)

    def _extract_type_from_valueref(self, value_ref):
        """Extract type from ValueRef(kind='python') or raw value."""
        from .valueref import ValueRef
        from .type_check import is_python_value

        if value_ref is None:
            return None

        if isinstance(value_ref, ValueRef):
            if not is_python_value(value_ref):
                raise TypeError(f"Expected Python type ValueRef, got {value_ref!r}")
            value = value_ref.value
        else:
            value = value_ref

        if isinstance(value, TypeReference):
            return value

        # None value -> void type (for return type annotation like -> None)
        if value is None:
            from .builtin_entities import void
            return void

        if isinstance(value, str):
            return TypeResolver.resolve_type(value, self.user_globals)

        return TypeResolver._require_type(value)

    @staticmethod
    def _require_type(value):
        """Validate evaluated and directly named runtime types identically."""
        from .builtin_entities.base import _is_type_like

        if not _is_type_like(value):
            raise TypeError(f"Cannot use as type: {value} (type: {type(value)})")
        return value

    def annotation_to_llvm_type(self, annotation) -> ir.Type:
        """
        Parse type annotation and return LLVM type.

        This is a convenience method that combines parse_annotation and
        extraction of LLVM type.

        Args:
            annotation: AST node representing a type annotation

        Returns:
            LLVM IR type
        """
        with report_type_errors(annotation):
            builtin_type = self.parse_annotation(annotation)
            if builtin_type is None:
                logger.error(f"Cannot resolve type annotation: {annotation}",
                             node=annotation, exc_type=TypeError)
            return builtin_type.get_llvm_type(self.module_context)

    @staticmethod
    def is_reference(value):
        return isinstance(value, (str, TypeReference))

    @staticmethod
    def resolve_type(value, namespace=None, *, required=True, freeze=False):
        """Observe names, or prepare and freeze a deferred expression.

        Optional observations never execute a deferred constructor. Explicit
        preparation evaluates it once per successful session binding; failed
        preparation leaves its references available for a later retry.
        """
        if not TypeResolver.is_reference(value):
            return value
        from .session import CompileSession
        graph = CompileSession.current().type_graph
        with graph._lock:
            if freeze and graph._preparation is None:
                with graph.binding_transaction():
                    resolved = TypeResolver._resolve_type(value, namespace, required, True, graph)
                    if resolved is not None:
                        graph.prepare_type(resolved)
                    return resolved
            return TypeResolver._resolve_type(value, namespace, required, freeze, graph)

    @staticmethod
    def bind_type_references(pc_type, namespace=None, *, self_types=None, local_lookup=None):
        """Capture scope for type components, preserving string labels and tags."""
        from .builtin_entities.base import _is_type_like

        def reference(value):
            expression = value.expression if isinstance(value, TypeReference) else value
            if isinstance(value, TypeReference):
                owner = getattr(value.namespace, 'type_owner_name', None)
                if self_types is not None and owner in self_types:
                    value.namespace[owner] = self_types[owner]
                    scope = getattr(value.namespace, 'type_scope', None)
                    if scope is not None:
                        scope.define(owner, self_types[owner])
                    if expression == owner:
                        return self_types[owner]
                return value
            if (namespace is not None and expression.isidentifier()
                    and getattr(namespace, 'type_scope', None) is None
                    and getattr(namespace, 'type_owner_namespace', None) is None):
                found, local = local_lookup(expression) if local_lookup else (False, None)
                known = local if found else TypeResolver._lookup_name(
                    namespace, expression, registry=False)
                if _is_type_like(known):
                    return known
            scope = TypeResolver._reference_namespace(expression, namespace)
            if local_lookup is not None:
                for name in TypeResolver.expression_names(expression):
                    found, value = local_lookup(name)
                    if found:
                        scope[name] = value
            known = (TypeResolver._lookup_name(scope, expression, registry=False)
                     if expression.isidentifier() else _MISSING)
            return known if _is_type_like(known) else TypeReference(expression, scope)

        return TypeResolver._map_type_components(pc_type, reference)

    @staticmethod
    def resolve_signature_types(info):
        """Use the same completed signature for codegen and Python adapters."""
        from .type_graph import prepare_type
        binding = getattr(info, 'binding_state', None)
        namespace = getattr(binding, 'compilation_globals', None)
        from .session import CompileSession
        graph = CompileSession.current().type_graph
        nodes = info.annotation_nodes()
        source = info.diagnostic_source
        parameters = {}
        with graph._lock, graph.binding_transaction():
            for name, pc_type in info.param_type_hints.items():
                with logger.at_node(nodes.get(name, info.ast_node), source=source):
                    parameters[name] = TypeResolver._resolve_type_components(
                        pc_type, namespace, freeze=True)
            with logger.at_node(nodes.get('return'), source=source):
                result = (TypeResolver._resolve_type_components(
                    info.return_type_hint, namespace, freeze=True)
                    if info.return_type_hint is not None else None)
            for name, pc_type in parameters.items():
                with logger.at_node(nodes.get(name, info.ast_node), source=source):
                    prepare_type(pc_type)
            with logger.at_node(nodes.get('return'), source=source):
                prepare_type(result)
        info.param_type_hints.update(parameters)
        info.return_type_hint = result

    @staticmethod
    def _is_definition_frame(frame, definition, parent):
        if frame.f_globals.get('__name__') != definition.__module__:
            return False
        if not parent:
            return frame.f_code.co_name == '<module>'
        qualname = getattr(frame.f_code, 'co_qualname', None)
        if qualname is not None:
            return qualname == parent

        # Python 3.10 stores nested definition code in the parent's constants.
        # Code identity keeps equally named caller scopes out of the capture.
        code = getattr(definition, '__code__', None)
        if code is not None:
            return any(constant is code for constant in frame.f_code.co_consts)
        # Class-body code starts by storing its qualified name in __qualname__.
        return any(
            isinstance(constant, CodeType)
            and not constant.co_flags & inspect.CO_NEWLOCALS
            and constant.co_consts
            and constant.co_consts[0] == definition.__qualname__
            for constant in frame.f_code.co_consts)

    @staticmethod
    def _annotation_scope(frame, local_values):
        """Recover the lexical scope of a CPython deferred annotation callback."""
        annotation_code = frame.f_code
        owner_namespace = local_values.get('__classdict__')
        # The callback's arguments do not belong to the annotation scope.
        local_values = {
            name: local_values[name] for name in annotation_code.co_freevars
            if name != '__classdict__' and name in local_values
        }
        if owner_namespace is not None:
            local_values = ChainMap(owner_namespace, local_values)

        def declaration_scope(code):
            # Class bodies have already returned when their decorators read
            # annotations. Their code remains in the enclosing constants.
            for constant in code.co_consts:
                if constant is annotation_code:
                    return code
                if (isinstance(constant, CodeType)
                        and not constant.co_flags & inspect.CO_NEWLOCALS):
                    declaration = declaration_scope(constant)
                    if declaration is not None:
                        return declaration
            return None

        scope_frame = frame.f_back
        while scope_frame is not None:
            if scope_frame.f_globals is frame.f_globals:
                declaration = declaration_scope(scope_frame.f_code)
                if declaration is not None:
                    owner = None
                    if owner_namespace is not None:
                        owner = declaration.co_name
                        if declaration is scope_frame.f_code:
                            scope_frame = scope_frame.f_back
                    return (ChainMap(local_values, scope_frame.f_locals),
                            scope_frame, owner, owner_namespace)
            scope_frame = scope_frame.f_back
        return local_values, None, None, owner_namespace

    @staticmethod
    def capture_type_namespace(names=None, *, definition=None):
        """Capture names from the definition's lexical activation."""
        from .decorators.visible import AccessibleSymbols

        if definition is not None and names is None:
            names = set()
            for annotation in getattr(definition, '__annotations__', {}).values():
                if isinstance(annotation, str):
                    names.update(TypeResolver.expression_names(annotation))
                else:
                    def observe(value):
                        expression = (value.expression
                                      if isinstance(value, TypeReference) else value)
                        names.update(TypeResolver.expression_names(expression))
                        return value
                    TypeResolver._map_type_components(annotation, observe)
        frame = inspect.currentframe()
        try:
            frame = frame.f_back
            parent = (definition.__qualname__.rsplit('.', 1)[0]
                      if definition is not None and '.' in definition.__qualname__ else '')
            parent = parent.removesuffix('.<locals>')
            while frame is not None:
                module = str(frame.f_globals.get('__name__', ''))
                if definition is not None:
                    if TypeResolver._is_definition_frame(frame, definition, parent):
                        break
                elif (not (module == 'pythoc' or module.startswith('pythoc.'))
                      or module.startswith(('pythoc.std', 'pythoc.libc'))):
                    break
                frame = frame.f_back
            if frame is None:
                return AccessibleSymbols()
            global_values = frame.f_globals
            local_values = frame.f_locals
            owner = None
            owner_namespace = None
            scope_frame = frame
            if sys.version_info >= (3, 14) and frame.f_code.co_name == '__annotate__':
                local_values, scope_frame, owner, owner_namespace = (
                    TypeResolver._annotation_scope(frame, local_values))
            elif '__module__' in local_values and '__qualname__' in local_values:
                owner = local_values['__qualname__'].rsplit('.', 1)[-1]
                owner_namespace = local_values
                scope_frame = frame.f_back
            requested = set(global_values) | set(local_values) if names is None else set(names)
            namespace = {name: local_values[name] if name in local_values
                         else global_values[name] for name in requested
                         if name in local_values or name in global_values}
            if owner is not None:
                namespace.pop(owner, None)
            result = AccessibleSymbols(namespace, live_globals=global_values)
            result.type_owner_name = owner
            result.type_owner_namespace = owner_namespace
            if scope_frame is not None and scope_frame.f_locals is not scope_frame.f_globals:
                from .session import CompileSession
                scopes = CompileSession.current().type_graph.type_scopes
                scope = scopes.get(id(scope_frame))
                if scope is None:
                    local_names = frozenset(scope_frame.f_code.co_varnames
                                            + scope_frame.f_code.co_cellvars
                                            + scope_frame.f_code.co_freevars)
                    scope = _TypeScope(scope_frame.f_code, local_names)
                scope_locals = scope_frame.f_locals
                missing = requested.intersection(scope.local_names).difference(scope_locals)
                scope.pending.update(missing - scope.declarations.keys())
                if scope.pending:
                    scope.frame = scope_frame
                    scopes[id(scope_frame)] = scope
                result.type_scope = scope
                result.type_locals = {name: value for name, value in scope_locals.items()
                                      if name in requested}
            return result
        finally:
            del frame

    @staticmethod
    @lru_cache(maxsize=4096)
    def expression_names(expression):
        names = set()
        for node in ast.walk(TypeResolver._dependency_tree(expression)):
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                try:
                    names.update(TypeResolver.expression_names(node.value))
                except SyntaxError:
                    pass
        return frozenset(names)

    @staticmethod
    def reference_key(value):
        """Distinguish lexical references while preserving shared opaque tags."""
        if isinstance(value, TypeReference):
            names = TypeResolver.expression_names(value.expression)
            owner = getattr(value.namespace, 'type_owner_name', None)
            if owner in names:
                return (value.expression, id(value.namespace.type_owner_namespace))
            scope = getattr(value.namespace, 'type_scope', None)
            if scope is not None and names.intersection(scope.local_names):
                return (value.expression, id(scope))
            return (value.expression, None)
        return (value, None)

    @staticmethod
    def publish_type_definition(name, pc_type):
        """Make a local declaration visible to references from this factory call."""
        if not isinstance(pc_type, type):
            return
        namespace = TypeResolver.capture_type_namespace((), definition=pc_type)
        scope = getattr(namespace, 'type_scope', None)
        if scope is not None and name in scope.local_names:
            scope.define(name, pc_type)

    @staticmethod
    def _missing_expression_names(expression, namespace, *, registry=True):
        """Check immediate dependencies before executing any annotation code."""
        return [name for name in TypeResolver._immediate_expression_names(expression)
                if TypeResolver._lookup_name(namespace, name, registry=registry) is _MISSING]

    @staticmethod
    @lru_cache(maxsize=4096)
    def _immediate_expression_names(expression):
        tree = TypeResolver._dependency_tree(expression)
        node = tree.body
        while isinstance(node, ast.Constant) and isinstance(node.value, str):
            expression = node.value
            tree = TypeResolver._dependency_tree(expression)
            node = tree.body
        symbols = symtable.symtable(
            ast.unparse(tree), '<annotation>', 'eval').get_symbols()
        return tuple(symbol.get_name() for symbol in symbols if symbol.is_referenced())

    @staticmethod
    def _reference_namespace(expression, namespace):
        """Capture expression dependencies, without copying a module per name."""
        from .decorators.visible import AccessibleSymbols

        names = TypeResolver.expression_names(expression)
        if namespace is None:
            return TypeResolver.capture_type_namespace(names)
        captured = {}
        for name in names:
            value = TypeResolver._lookup_name(namespace, name, registry=False)
            if value is not _MISSING:
                captured[name] = value
        live = getattr(namespace, 'live_globals', None)
        result = AccessibleSymbols(
            captured, live_globals=live if live is not None else namespace)
        result.type_scope = getattr(namespace, 'type_scope', None)
        result.type_owner_name = getattr(namespace, 'type_owner_name', None)
        result.type_owner_namespace = getattr(namespace, 'type_owner_namespace', None)
        local = getattr(namespace, 'type_locals', None)
        result.type_locals = (
            {name: value for name, value in local.items() if name in names}
            if local is not None else None)
        return result

    @staticmethod
    def _resolution_namespace(namespace, names):
        """Use captures, then late defining-module names, then the session registry."""
        result = {}
        for name in (*names, '__builtins__', '__name__', '__file__', '__package__'):
            value = TypeResolver._lookup_name(namespace, name)
            if value is not _MISSING:
                result[name] = value
        return result

    @staticmethod
    def _resolve_type_components(pc_type, namespace=None, *, freeze=False):
        """Resolve a type's components once at a compilation boundary."""
        def reference(value):
            resolved = TypeResolver.resolve_type(value, namespace, required=False, freeze=freeze)
            return value if resolved is None else resolved

        root = TypeResolver.resolve_type(pc_type, namespace, freeze=freeze)
        return TypeResolver._map_type_components(root, reference)

    @staticmethod
    def _lookup_name(namespace, name, *, registry=True):
        if namespace is not None:
            if name == getattr(namespace, 'type_owner_name', None):
                return namespace.get(name, _MISSING)
            owner = getattr(namespace, 'type_owner_namespace', None)
            if owner is not None and name in owner:
                return owner[name]
            scope = getattr(namespace, 'type_scope', None)
            if scope is not None and name in scope.local_names:
                captured = getattr(namespace, 'type_locals', None)
                if captured is not None and name in captured:
                    return captured[name]
                return scope.lookup(name)
            if name in namespace:
                return namespace[name]
            live = getattr(namespace, 'live_globals', None)
            if live is not None and name in live:
                return live[name]
        from .session import CompileSession
        value = (CompileSession.current().forward_refs.get_defined_type(name)
                 if registry else None)
        if value is None:
            from .builtin_entities import get_builtin_entity
            value = get_builtin_entity(name)
        return _MISSING if value is None else value

    @staticmethod
    def _dependency_tree(expression):
        """Project PythoC labels away for dependency analysis, never execution."""
        return _DependencySyntax().visit(ast.parse(expression, mode='eval'))

    @staticmethod
    def _resolve_type(value, namespace, required, freeze, graph):
        seen = set()
        references = []
        while isinstance(value, (str, TypeReference)):
            reference = value if isinstance(value, TypeReference) else None
            binding = graph.get_binding(reference) if reference is not None else None
            if binding is not None and binding.frozen:
                value = binding.value
                continue
            if isinstance(value, TypeReference):
                references.append(value)
                namespace = value.namespace
                expression = value.expression
            else:
                expression = value
            key = (expression, id(namespace))
            if key in seen:
                raise TypeError(f'Cyclic type alias: {expression}')
            seen.add(key)
            direct = (TypeResolver._lookup_name(namespace, expression)
                      if expression.isidentifier() else _MISSING)
            if direct is not _MISSING:
                value = direct
            else:
                missing = (
                    [expression]
                    if expression.isidentifier() and not keyword.iskeyword(expression)
                    else TypeResolver._missing_expression_names(expression, namespace))
                if missing:
                    graph.record_bindings(references, None, False)
                    if not required:
                        return None
                    raise UnresolvedTypeName(f"Type annotation name {missing[0]!r} is not defined")
                if not freeze and graph._preparation is None:
                    if not required:
                        return None
                    raise TypeError('Deferred type expressions require preparation: ' + expression)
                names = TypeResolver.expression_names(expression)
                bindings = TypeResolver._resolution_namespace(namespace, names)
                if key in graph.resolving_expressions:
                    raise TypeError(f'Cyclic type expression: {expression}')
                graph.resolving_expressions.add(key)
                try:
                    evaluation_namespace = TypeResolver._reference_namespace(
                        expression, namespace)
                    evaluation_namespace.update(bindings)
                    value = TypeResolver(user_globals=evaluation_namespace).parse_annotation(
                        expression)
                finally:
                    graph.resolving_expressions.remove(key)
            if not isinstance(value, (str, TypeReference)):
                try:
                    TypeResolver._require_type(value)
                except TypeError as error:
                    raise TypeError(
                        f'Invalid type annotation {expression!r}: {error}') from error
        graph.record_bindings(references, value, freeze)
        return value

    @staticmethod
    def _map_type_components(pc_type, reference):
        """Rebuild changed constructors, leaving named declarations authoritative."""
        memo = {}

        def bind(value):
            if isinstance(value, (str, TypeReference)):
                result = reference(value)
                return result if isinstance(result, (str, TypeReference)) else bind(result)
            if not isinstance(value, type):
                return value
            if id(value) in memo:
                return memo[id(value)]
            memo[id(value)] = value
            mapper = getattr(value, 'map_type_components', None)
            result = mapper(bind) if mapper is not None else value
            memo[id(value)] = result
            return result

        return bind(pc_type)
