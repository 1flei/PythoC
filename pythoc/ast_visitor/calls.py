"""
Calls mixin for LLVMIRVisitor
"""

import ast

from ..builtin_entities.defer import defer
from ..builtin_entities.base import BuiltinType
from ..builtin_entities.python_type import PythonType
from ..builtin_entities.types import ptr
from ..call_normalization import (
    CallArguments, native_fixed_parameters, normalize_call_args, prepare_call_target,
)
from ..logger import logger
from ..valueref import read_value_carrier


class CallsMixin:
    """Mixin containing calls-related visitor methods"""
    
    def visit_Call(self, node: ast.Call):
        """Handle function calls with unified call protocol.

        The visitor evaluates the callee, positional and keyword arguments,
        then binds parameters and packs typed collectors into literal carriers
        before delegating to ``ValueRefDispatcher.handle_call()``.
        """
        return self._visit_call_with_target(node, self.visit_expression(node.func))

    def _visit_call_with_target(self, node, target):
        """Evaluate arguments once, reusing an already resolved callee."""
        # An argument can replace the function pointer in the original slot.
        target = self.read_rvalue(target, name=getattr(node.func, 'id', None))
        if len(node.args) == 1 and not node.keywords and not isinstance(node.args[0], ast.Starred):
            protocol = target.type_hint
            if type(protocol) is PythonType and target.is_python_value():
                callee = target.get_python_value()
                if isinstance(callee, type) and issubclass(callee, BuiltinType):
                    dispatch = getattr(callee.handle_type_call, '__func__', None)
                    if (dispatch in (BuiltinType.handle_type_call.__func__,
                                     ptr.handle_type_call.__func__)
                            and getattr(callee, '_pc_call_signature', None) is None
                            and getattr(callee, '_func_info', None) is None):
                        arg = protocol.evaluate_call_argument(self, node.args[0])
                        return self.value_dispatcher.handle_call(target, (arg,), node)
        func_ref, positional_args = prepare_call_target(target)
        native_parameters = native_fixed_parameters(func_ref, node)
        # The first argument of defer determines the signature of the captured call.
        deferred = func_ref.is_python_value() and func_ref.get_python_value() is defer
        argument_offset = int(deferred)

        evaluate_argument = getattr(
            func_ref.type_hint, "evaluate_call_argument", None
        )
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                values = self._expand_starred_struct(arg.value)
            else:
                value = (evaluate_argument(self, arg)
                         if evaluate_argument is not None
                         else self.visit_rvalue_expression(arg))
                values = (value,)
            for value in values:
                index = len(positional_args) - argument_offset
                if index < 0:
                    native_parameters = native_fixed_parameters(value, node)
                elif index < len(native_parameters):
                    _, carrier_type = native_parameters[index]
                    value = read_value_carrier(value, self.builder, carrier_type)
                positional_args.append(value)

        keywords = {}
        native_keywords = {} if deferred else dict(native_parameters)
        for keyword in node.keywords:
            if keyword.arg is None:
                logger.error('**kwargs splat in calls is not supported',
                             node=node, exc_type=TypeError)
            if keyword.arg in keywords:
                logger.error(f"duplicate keyword argument: '{keyword.arg}'",
                             node=node, exc_type=TypeError)
            value = self.visit_rvalue_expression(keyword.value)
            if keyword.arg in native_keywords:
                value = read_value_carrier(value, self.builder, native_keywords[keyword.arg])
            keywords[keyword.arg] = value
        args = normalize_call_args(
            func_ref, CallArguments(positional_args, keywords), node, visitor=self)

        return self.value_dispatcher.handle_call(func_ref, args, node)

    def _expand_starred_struct(self, struct_expr):
        """Expand a starred carrier through the shared unpack protocol."""
        from ..literal_protocol import get_unpack_values

        struct_val = self.visit_rvalue_expression(struct_expr)
        fields = get_unpack_values(self, struct_val, struct_expr)
        return [self.read_rvalue(field) for field in fields]
