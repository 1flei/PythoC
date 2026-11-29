"""Assign individual ELF sections to native data definitions."""

from copy import copy
from math import copysign

from llvmlite import binding, ir
from llvmlite.ir.values import _escape_string

from .logger import logger


def _is_zero(value):
    if isinstance(value, ir.Constant):
        value = value.constant
    if value is None:
        return True
    if isinstance(value, int):
        return value == 0
    if isinstance(value, float):
        return value == 0 and copysign(1, value) == 1
    if isinstance(value, bytearray):
        return not any(value)
    if isinstance(value, (list, tuple)):
        return all(_is_zero(item) for item in value)
    return False


def _may_need_relocation(value):
    if isinstance(value, (ir.GlobalValue, ir.FormattedConstant, ir.BlockAddress)):
        return True
    if isinstance(value, ir.Constant) and isinstance(value.constant, (list, tuple)):
        return any(_may_need_relocation(item) for item in value.constant)
    return False


def split_data_sections(module):
    """Render a module whose ordinary static data can be collected per symbol."""
    triple = binding.get_triple_parts(module.triple)
    if triple.ObjectFormat != 'ELF':
        logger.error('Individual data sections require an ELF object target', exc_type=ValueError)
    rendered = copy(module)
    rendered.globals = module.globals.copy()
    names = {}
    for name, alias in getattr(module, '_pc_native_aliases', {}).items():
        if alias.kind == 'alias':
            names.setdefault(alias.target.name, name)
    for name, variable in module.globals.items():
        if (not isinstance(variable, ir.GlobalVariable) or variable.initializer is None
                or variable.section or name.startswith('llvm.')
                or {'appending', 'available_externally', 'common'}.intersection(
                    variable.linkage.split())):
            continue
        if variable.storage_class.startswith('thread_local'):
            prefix = '.tbss' if _is_zero(variable.initializer) else '.tdata'
        elif variable.global_constant:
            prefix = '.rodata'
            if triple.OS != 'unknown' and _may_need_relocation(variable.initializer):
                prefix = '.data.rel.ro'
        else:
            prefix = '.bss' if _is_zero(variable.initializer) else '.data'
        sectioned = copy(variable)
        sectioned.section = _escape_string(f'{prefix}.{names.get(name, name)}')
        sectioned._clear_string_cache()
        rendered.globals[name] = sectioned
    return rendered
