"""Version-compatible native LLVM optimization pipelines."""

from contextlib import ExitStack, contextmanager

import llvmlite
from llvmlite import binding

from .config import config
from .target_layout import _create_target_machine


_HAS_DEFAULT_NEW_PM = hasattr(binding, 'create_pass_builder')
_PIPELINE_POLICY = 'llvm-default-v3'


def _validate_level(level):
    if type(level) is not int or not 0 <= level <= 3:
        raise ValueError('optimization level must be an integer from 0 to 3')


def _use_new_pm(level):
    # llvmlite 0.44 has the default new pipeline, but exposes GlobalDCE
    # as a standalone pass only through its legacy manager.
    return _HAS_DEFAULT_NEW_PM and (
        level != 0 or hasattr(binding.newpassmanagers.ModulePassManager,
                              'add_global_dead_code_eliminate_pass'))


def optimization_identity(level):
    """Identify output-affecting pipeline settings across cached builds."""
    _validate_level(level)
    manager = 'new' if _use_new_pm(level) else 'legacy'
    llvm_version = '.'.join(map(str, binding.llvm_version_info))
    return (f'{_PIPELINE_POLICY}:llvmlite={llvmlite.__version__}:'
            f'llvm={llvm_version}:pm={manager}:O{level}:size={config._opt_size}:'
            f'fast-math={int(config._fast_math)}:'
            f'discard-unused={int(config._discard_unused_definitions)}')


@contextmanager
def native_module(ir_text, level=None, *, emit_object=False):
    """Own one verified module and its target for the duration of a backend job."""
    if level is not None:
        _validate_level(level)
    run_passes = level is not None and (level != 0 or config._discard_unused_definitions)
    with ExitStack() as resources:
        context = resources.enter_context(binding.create_context())
        module = resources.enter_context(binding.parse_assembly(ir_text, context))
        module.verify()
        target_machine = None
        if run_passes or emit_object:
            target = binding.Target.from_triple(module.triple)
            target_machine = resources.enter_context(
                _create_target_machine(target, codemodel='default'))
        if run_passes:
            if _use_new_pm(level):
                _run_new(module, target_machine, level)
            else:
                _run_legacy(module, target_machine, level)
            module.verify()
        yield module, target_machine


def optimize_ir(ir_text, level):
    """Return optimized text for callers that explicitly request LLVM IR."""
    _validate_level(level)
    with native_module(ir_text, level) as (module, _):
        return str(module)


def _run_new(module, target_machine, level):
    options = {'speed_level': level}
    # LLVM 22 uses the optsize/minsize function attributes for size tuning.
    if binding.llvm_version_info < (22,):
        options['size_level'] = config._opt_size
    with binding.create_pipeline_tuning_options(**options) as tuning:
        # LLVM 22 can reuse one dynamic stack allocation across vector lanes.
        if binding.llvm_version_info[0] == 22 and level >= 2 and any(
            inst.opcode == 'alloca'
            for function in module.functions if not function.is_declaration
            for block in list(function.blocks)[1:]
            for inst in block.instructions
        ):
            tuning.loop_vectorization = False
        with binding.create_pass_builder(target_machine, tuning) as builder:
            manager = (builder.getModulePassManager() if level
                       else binding.create_new_module_pass_manager())
            with manager:
                if level == 0:
                    manager.add_global_dead_code_eliminate_pass()
                manager.run(module, builder)


def _run_legacy(module, target_machine, level):
    """Best-effort equivalent using the default pipeline of older LLVMs."""
    if level == 0:
        with binding.create_module_pass_manager() as manager:
            manager.add_global_dce_pass()
            manager.run(module)
        return
    with binding.create_pass_manager_builder() as builder:
        builder.opt_level = level
        builder.size_level = config._opt_size
        # Legacy bindings require explicitly installing the normal inliner.
        builder.inlining_threshold = 250 if level == 3 else 225
        builder.loop_vectorize = level >= 2
        builder.slp_vectorize = level >= 2
        builder.disable_unroll_loops = level < 2
        with binding.create_module_pass_manager() as manager:
            target_machine.add_analysis_passes(manager)
            builder.populate(manager)
            manager.run(module)
