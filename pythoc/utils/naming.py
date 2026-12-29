import hashlib
import json
import re

from .id_generator import get_next_id
from ..type_descriptor import specialization_key


class NormalizedSuffix(str):
    """Short display/path suffix with its lossless input identity attached."""

    def __new__(cls, value, identity):
        result = str.__new__(cls, value)
        result.identity = identity
        return result

    def differing_parameters(self, other):
        """Name the differing arguments of two dictionary specializations."""
        if self.identity[0] != 'dict' or other.identity[0] != 'dict':
            return ()
        left, right = dict(self.identity[1]), dict(other.identity[1])
        return tuple(sorted(key[1] for key in left.keys() | right.keys()
                            if key[0] == 'str' and left.get(key) != right.get(key)))


class AutomaticSuffix(NormalizedSuffix):
    """Use the same lexical inputs for specialization and registration."""

    def __new__(cls, value, identity):
        result = super().__new__(cls, value, identity)
        _, _, definitions = identity
        # Registration must see the same stable values as the suffix. Reading
        # raw containers again could introduce opaque, process-local atoms.
        result.inputs = {
            item.name: {name: json.dumps(key, separators=(',', ':'))
                        for name, key in item.bindings}
            for item in definitions
        }
        return result


def registration_inputs(suffix, name, symbols):
    if isinstance(suffix, AutomaticSuffix) and name in suffix.inputs:
        return suffix.inputs[name]
    return symbols


class AutomaticEffectSuffix(NormalizedSuffix):
    """The full identity already describes the selected providers."""


_SYMBOL_SAFE_RE = re.compile(r'[^0-9A-Za-z_]+')
_UNDERSCORE_RE = re.compile(r'_+')


def _symbol_safe_suffix(value):
    text = str(value)
    safe = _SYMBOL_SAFE_RE.sub('_', text)
    safe = _UNDERSCORE_RE.sub('_', safe).strip('_')
    if not safe:
        safe = "suffix"
    if safe == text and len(safe) <= 80:
        return safe

    digest = hashlib.md5(text.encode('utf-8')).hexdigest()[:8]
    prefix = safe[:64].rstrip('_')
    if not prefix:
        return f"hash_{digest}"
    return f"{prefix}_hash_{digest}"


def get_anonymous_suffix():
    """
    Generate unique anonymous suffix for dynamic functions.
    
    Returns:
        str: Unique suffix like '_anon1', '_anon2', etc.
    """
    return f'_anon{get_next_id()}'


def normalize_suffix(suffix):
    """
    Convert suffix parameter to a normalized string.
    
    Args:
        suffix: Can be:
            - str: use as-is
            - tuple/list/dict or compiled callable: encode specialization identity
            - PC type: use the lossless type ID
            - None: return None
    
    Returns:
        Normalized suffix string or None
    """
    from ..effect import EffectNamespace
    if isinstance(suffix, EffectNamespace):
        suffix = suffix._get_suffix()
    if suffix is None:
        return None
    if isinstance(suffix, NormalizedSuffix):
        return suffix
    
    identity = specialization_key(suffix)
    kind = identity[0]
    if kind in ('compiled-callable', 'tuple', 'list', 'dict'):
        text = json.dumps(identity, ensure_ascii=True, separators=(',', ':'))
    elif kind == 'pc-type':
        text = identity[1]
    elif isinstance(suffix, type):
        text = suffix.__name__
    else:
        text = str(suffix)
    return NormalizedSuffix(_symbol_safe_suffix(text), identity)
