"""A native signature whose carrier types have already been selected."""

from dataclasses import dataclass
import sys

from ..logger import logger
from ..source import SourceLocation


@dataclass(frozen=True)
class NativeABI:
    """Describe physical carriers on a definition, extern or func.

    Parameter entries are (index, attributes, alignment), with zero meaning
    default alignment. An indirect result is declared as a pointer parameter
    carrying sret; the annotated return type is void.
    """

    convention: str = 'ccc'
    parameters: tuple = ()
    result: tuple = ()

    def __post_init__(self):
        node = SourceLocation.from_frame(sys._getframe(2))
        if self.convention not in ('ccc', 'win64cc', 'x86_64_sysvcc', 'x86_stdcallcc'):
            logger.error(f'Unsupported native calling convention {self.convention!r}',
                         node=node, exc_type=ValueError)
        parameters = tuple(sorted(
            (index, tuple(sorted(set(attributes))), alignment)
            for index, attributes, alignment in self.parameters
        ))
        if len({index for index, _, _ in parameters}) != len(parameters):
            logger.error('Native parameter attributes must have unique indices',
                         node=node, exc_type=ValueError)
        for index, attributes, alignment in parameters:
            if index < 0 or alignment < 0 or alignment & (alignment - 1):
                logger.error('Invalid native parameter index or alignment',
                             node=node, exc_type=ValueError)
            if set(attributes) - {'sret', 'byval', 'inreg', 'signext', 'zeroext'}:
                logger.error('Unsupported native parameter attribute',
                             node=node, exc_type=ValueError)
        result = tuple(sorted(set(self.result)))
        if set(result) - {'inreg', 'signext', 'zeroext'}:
            logger.error('Unsupported native return attribute', node=node, exc_type=ValueError)
        object.__setattr__(self, 'parameters', parameters)
        object.__setattr__(self, 'result', result)

    @property
    def identity(self):
        return self.convention, self.parameters, self.result

    def __call__(self, function_type):
        """Attach the ABI to a standalone func[...] type."""
        from ..builtin_entities.func import func

        if (not isinstance(function_type, type) or not issubclass(function_type, func)
                or function_type.param_types is None):
            node = logger.current_location() or SourceLocation.from_frame(sys._getframe(1))
            logger.error('NativeABI expects a func[...] type',
                         node=node, exc_type=TypeError)
        return type(function_type.__name__, (function_type,), {'_native_abi': self})


def _validate_native_abi(value, node):
    if not isinstance(value, NativeABI):
        logger.error('native_abi must be a NativeABI', node=node, exc_type=TypeError)
