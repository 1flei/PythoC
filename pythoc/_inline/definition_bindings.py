"""Prepare lexical references before an AST body enters a consumer's scope."""

import ast
import builtins
import copy
from dataclasses import dataclass

from ..utils.ast_targets import iter_bound_names
from .names import ExpansionNames, visitor_expansion_names
from .renaming import ScopedVariableRenamer, _parameters
from .scope_analyzer import ScopeAnalyzer, ScopeContext


_UNBOUND = object()


@dataclass(frozen=True, eq=False)
class DefinitionSymbol:
    """Identity of a Python symbol selected in its definition environment."""

    name: str
    value: object = _UNBOUND

    def __deepcopy__(self, memo):
        return self


def symbol_expression(name, value):
    node = ast.Name(id=name, ctx=ast.Load())
    node._definition_symbol = DefinitionSymbol(name, value)
    return node


def materialize_definition_symbols(syntax, globals_, *, names=None):
    """Materialize bound names, copying only paths containing replacements."""
    names = names if names is not None else ExpansionNames()
    names.reserve_ast(syntax)
    names.reserve(globals_)
    aliases = {}
    values = {}

    class Materializer(ast.NodeTransformer):
        def generic_visit(self, node):
            result = node
            for field, value in ast.iter_fields(node):
                replacement = value
                if isinstance(value, list):
                    for index, item in enumerate(value):
                        rewritten = (self.visit(item)
                                     if isinstance(item, ast.AST) else item)
                        if rewritten is not item:
                            if replacement is value:
                                replacement = list(value)
                            replacement[index] = rewritten
                elif isinstance(value, ast.AST):
                    replacement = self.visit(value)
                if replacement is not value:
                    if result is node:
                        result = copy.copy(node)
                    setattr(result, field, replacement)
            return result

        def visit_Name(self, node):
            symbol = getattr(node, '_definition_symbol', None)
            if symbol is None:
                return node
            if symbol not in aliases:
                alias = names.fresh('_definition_' + symbol.name)
                aliases[symbol] = alias
                if symbol.value is not _UNBOUND:
                    values[alias] = symbol.value
            result = copy.copy(node)
            result.id = aliases[symbol]
            result._pc_source_name = symbol.name
            del result._definition_symbol
            return result

    return Materializer().visit(syntax), values


def _attach_symbols(syntax, aliases, values):
    symbols = {alias: DefinitionSymbol(name, values.get(alias, _UNBOUND))
               for name, alias in aliases.items()}
    for node in ast.walk(syntax):
        if (isinstance(node, ast.Name) and node.id in symbols
                and not hasattr(node, '_definition_symbol')):
            node._definition_symbol = symbols[node.id]


@dataclass
class BoundDefinition:
    syntax: ast.FunctionDef
    globals: dict
    references: dict
    reference_names: dict


def _global_aliases(syntax, globals_, protected, names):
    from ..builtin_entities import get_builtin_entity
    from ._intrinsics import _PC_INTRINSICS

    referenced = {node.id for node in ast.walk(syntax)
                  if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    aliases = {name: names.fresh('_definition_' + name)
               for name in sorted(referenced - protected)}
    values = {}
    for name, alias in aliases.items():
        if name in globals_:
            values[alias] = globals_[name]
        elif name == '__pc_intrinsics':
            values[alias] = _PC_INTRINSICS
        else:
            builtin = get_builtin_entity(name)
            if builtin is not None:
                values[alias] = builtin
            elif name in vars(builtins):
                values[alias] = vars(builtins)[name]
        # An unresolved name retains a fresh unbound identifier. It cannot
        # accidentally resolve to a same-named consumer local, even later.
    return aliases, values


def bind_definition(syntax, globals_, references=None, *, names=None,
                    copy_syntax=True):
    """Rename accesses to original bindings, copying borrowed syntax by default."""
    from ..type_resolver import TypeResolver
    if copy_syntax:
        syntax = copy.deepcopy(syntax)
    for parameter in _parameters(syntax.args):
        parameter.annotation = TypeResolver.annotation_expression(
            parameter.annotation)
    syntax.returns = TypeResolver.annotation_expression(syntax.returns)
    references = references or {}
    globals_ = dict(globals_ or {})
    names = names if names is not None else ExpansionNames()
    names.reserve_ast(syntax)
    names.reserve(globals_)
    _, local, parameters = ScopeAnalyzer(ScopeContext(set(references))).analyze(
        syntax.body, _parameters(syntax.args))
    bound = local | parameters
    captures = {name: names.fresh('_capture_' + name)
                for name in sorted(references.keys() - bound)}
    global_names, global_values = _global_aliases(
        syntax, globals_, bound | references.keys(), names)
    renamer = ScopedVariableRenamer(
        {**{name: name for name in bound}, **captures}, global_names)
    prepared = syntax
    prepared.body = [renamer.visit(statement) for statement in prepared.body]
    for parameter in _parameters(prepared.args):
        if parameter.annotation is not None:
            parameter.annotation = renamer.visit(parameter.annotation)
    if prepared.returns is not None:
        prepared.returns = renamer.visit(prepared.returns)
    _attach_symbols(prepared, global_names, global_values)
    globals_.update(global_values)
    capture_names = {}
    if captures:
        used = set()
        for node in ast.walk(prepared):
            if isinstance(node, ast.Name):
                used.add(node.id)
            elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
                used.add(node.name)
            elif isinstance(node, ast.MatchMapping):
                used.add(node.rest)
        capture_names = {alias: name for name, alias in captures.items()
                         if alias in used}
    return BoundDefinition(
        prepared, globals_,
        {alias: references[name] for alias, name in capture_names.items()},
        capture_names)


def bind_consumer_globals(visitor, body, target):
    """Keep consumer globals independent of the producer's definition scope."""
    scope = set(visitor.scope_manager.get_all_visible())
    scope.update(iter_bound_names(target))
    _, local, _ = ScopeAnalyzer(ScopeContext(scope)).analyze(body, [])
    scope.update(local)
    globals_ = visitor.ctx.user_globals or {}
    names = visitor_expansion_names(visitor)
    syntax = ast.Module(body=body, type_ignores=[])
    global_names, global_values = _global_aliases(syntax, globals_, scope, names)
    renamer = ScopedVariableRenamer({name: name for name in scope}, global_names)
    prepared = [renamer.visit(copy.deepcopy(statement)) for statement in body]
    _attach_symbols(ast.Module(body=prepared, type_ignores=[]),
                    global_names, global_values)
    return prepared, global_values
