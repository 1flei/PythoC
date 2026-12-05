"""
LLVM Compiler using llvmlite
Enhanced version with modular architecture and comprehensive functionality
"""

import ast
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List
from llvmlite import ir, binding
from .ast_visitor import LLVMIRVisitor
from .type_resolver import TypeResolver
from .logger import logger
from .source import SourceLocation
from .config import config
from .debug_info import DebugInfoBuilder, MetadataModule
from .optimization import _validate_level, native_module
from .ir_helpers import render_native_module
from .target_layout import (
    _target_machine_cache_key,
    configured_target_triple,
    default_target_triple,
    get_target_machine,
    target_machine_identity,
)

# Initialize LLVM
# llvmlite 0.45+ auto-initializes core; calling initialize() raises RuntimeError.
try:
    binding.initialize()
except RuntimeError:
    pass
binding.initialize_native_target()
binding.initialize_native_asmprinter()
binding.initialize_native_asmparser()



def _object_emitter_identity(emitter):
    if emitter is not None:
        identity = getattr(emitter, 'identity', None)
        if not isinstance(identity, str) or not identity:
            logger.error('An external object emitter requires a nonempty identity',
                         exc_type=ValueError)
        return identity
    return ''


def object_codegen_settings():
    """The target and object settings that determine binary compatibility."""
    settings = (config._relocation_model, config._frame_pointer,
                config._emit_storage_readers)
    return (configured_target_triple(), config._object_module_flags,
            _object_emitter_identity(config._object_emitter), settings)


_NATIVE_OPTIONS = (
    '_target_triple', 'target_cpu', 'target_features', '_object_module_flags',
    '_object_emitter', '_relocation_model', '_frame_pointer', '_emit_storage_readers',
    '_opt_size', '_fast_math', '_discard_unused_definitions',
)


@dataclass
class _ResolvedFunctionDeclaration:
    """Compiler-local callable declaration data."""
    param_names: List[str]
    param_type_hints: Dict[str, Any]
    return_type_hint: Any
    varargs: Any
    kwargs: Any = None

    @property
    def has_llvm_varargs(self) -> bool:
        return self.varargs.has_llvm_varargs

class LLVMCompiler:
    """Enhanced LLVM compiler using llvmlite"""
    
    def __init__(self, user_globals=None, *, native_options=None):
        self.module = None
        self.compiled_functions = []
        self._debug_info = None

        self.user_globals = user_globals or {}  # User code's global namespace
        self._native_options = (
            {name: getattr(config, name) for name in _NATIVE_OPTIONS}
            if native_options is None else native_options
        )
        with self.native_scope():
            self.object_settings = object_codegen_settings()
            self.machine_identity = target_machine_identity()
            self.create_module()

    def native_scope(self):
        return config.override(**self._native_options)

    def scratch(self):
        return LLVMCompiler(self.user_globals, native_options=self._native_options)

    def update_globals(self, user_globals):
        """Update user globals"""
        self.user_globals = user_globals
    
    def create_module(self, name: str = "main"):
        """Create a new LLVM module"""
        self._optimization_level = None
        self._optimized_ir = None
        self.module = MetadataModule(name=name, context=ir.Context())
        triple = configured_target_triple()
        if (triple != default_target_triple()
                and {'native', 'host'}.intersection((config.target_cpu, config.target_features))):
            logger.error('Host CPU settings cannot be used for a foreign target',
                         node=logger.current_location(), exc_type=ValueError)
        self.module.triple = triple
        # Set data layout for correct struct size calculation
        target_machine = get_target_machine(triple)
        self.module.data_layout = target_machine.target_data
        i32 = ir.IntType(32)
        for name, value in config._object_module_flags:
            flag = self.module.add_metadata([
                ir.Constant(i32, 1), ir.MetaDataString(self.module, name), ir.Constant(i32, value),
            ])
            self.module.add_named_metadata('llvm.module.flags', flag)
        return self.module
    
    
    def _get_debug_info(self, source_file: str):
        """Return the DebugInfoBuilder for the current module, if enabled."""
        if not config.debug_info:
            return None
        if self._debug_info is None or self._debug_info.module is not self.module:
            self._debug_info = DebugInfoBuilder(self.module, source_file)
        return self._debug_info

    def _resolve_function_declaration(
        self,
        ast_node: ast.FunctionDef,
        param_type_hints: dict = None,
        return_type_hint=None,
        user_globals: dict = None,
    ) -> _ResolvedFunctionDeclaration:
        """Resolve the PythoC signature of a function declaration."""
        from .ast_visitor.varargs import resolve_varargs
        from .builtin_entities.types import void

        user_globals = user_globals or self.user_globals
        type_resolver = TypeResolver(self.module.context, user_globals=user_globals)

        resolved_param_type_hints: Dict[str, Any] = {}
        param_names: List[str] = []

        from .call_normalization import native_positional_parameters
        for arg in native_positional_parameters(ast_node):
            if param_type_hints and arg.arg in param_type_hints:
                pc_type = param_type_hints[arg.arg]
            elif arg.annotation:
                pc_type = type_resolver.resolve_annotation(arg.annotation, arg.annotation)
            else:
                logger.error(f"Parameter '{arg.arg}' has no type annotation",
                             node=arg, exc_type=TypeError)

            if pc_type is None:
                logger.error(f"Parameter '{arg.arg}' has invalid type annotation",
                             node=arg, exc_type=TypeError)

            resolved_param_type_hints[arg.arg] = pc_type
            param_names.append(arg.arg)

        if return_type_hint is not None:
            resolved_return_type = return_type_hint
        elif ast_node.returns:
            resolved_return_type = type_resolver.resolve_annotation(ast_node.returns, ast_node.returns)
        else:
            resolved_return_type = void

        if resolved_return_type is None:
            resolved_return_type = void

        varargs = resolve_varargs(ast_node, type_resolver)
        if varargs.is_typed and varargs.param_name is not None:
            resolved_param_type_hints.pop(varargs.param_name, None)
            # *args: T -> single parameter of type T (symmetric with **kwargs: T)
            param_names.append(varargs.param_name)
            resolved_param_type_hints[varargs.param_name] = varargs.parsed_type

        # **kwargs: T -> add a single parameter of type T
        from .ast_visitor.varargs import resolve_kwargs
        resolved_kwargs = resolve_kwargs(ast_node, type_resolver)
        if resolved_kwargs.is_typed:
            param_names.append(resolved_kwargs.param_name)
            resolved_param_type_hints[resolved_kwargs.param_name] = resolved_kwargs.parsed_type

        return _ResolvedFunctionDeclaration(
            param_names=param_names,
            param_type_hints=resolved_param_type_hints,
            return_type_hint=resolved_return_type,
            varargs=varargs,
            kwargs=resolved_kwargs,
        )

    def compile_function_from_ast(
        self,
        ast_node: ast.FunctionDef,
        source_code: str = None,
        reset_module: bool = False,
        param_type_hints: dict = None,
        return_type_hint = None,
        user_globals: dict = None,
        group_key = None,
        func_state = None,
        source_start_line: int = 1,
        original_name: str = None,
        *,
        source_file: str = None,
    ) -> ir.Function:
        """
        Compile a function directly from an AST node (meta-programming support)

        This is used for runtime-generated functions where we have the AST
        but not necessarily the original source file.

        Args:
            ast_node: The AST FunctionDef node to compile
            source_code: Optional source code string (for debugging/context)
            reset_module: If True, create a fresh module; if False, add to existing module
            param_type_hints: Optional dict mapping parameter names to PC types (for meta-programming)
            return_type_hint: Optional return type hint (for meta-programming)
            source_file: File containing the input syntax, when available.
            source_start_line: 1-based line number of the first line of ``source_code``
                in the original source file.  Used to map AST line numbers to
                absolute file lines for debug info.
            original_name: Original (unmangled) function name for debug display.

        Returns:
            The compiled LLVM function
        """
        if source_file is None:
            source_file = getattr(func_state, 'source_file', None) or (
                group_key[0] if group_key else None)
        source = (source_file, source_start_line - 1)
        location_node = ast_node
        if source_file is None:
            location_node = logger.current_location() or SourceLocation.from_frame(sys._getframe(1))
        with logger.at_node(location_node, source=source):
            return self._lower_function_from_ast(
                ast_node, reset_module, param_type_hints, return_type_hint,
                user_globals, group_key, func_state, source, original_name)

    def _lower_function_from_ast(
        self, ast_node, reset_module, param_type_hints, return_type_hint,
        user_globals, group_key, func_state, source, original_name,
    ):
        logger.debug(f"compile_function_from_ast: {ast_node.name}")

        # Any new body added to the module invalidates previously cached optimized IR.
        self._optimization_level = None
        self._optimized_ir = None

        # Only create a fresh module if requested or if no module exists
        if reset_module or self.module is None:
            self.module = self.create_module()
            self.compiled_functions.clear()
        
        # Check if function already exists in module (e.g., from forward declaration)
        existing_func = None
        try:
            existing_func = self.module.get_global(ast_node.name) if ast_node.name else None
        except KeyError:
            # Function doesn't exist yet, which is fine
            pass

        user_globals = user_globals or self.user_globals
        resolved_decl = self._resolve_function_declaration(
            ast_node,
            param_type_hints=param_type_hints,
            return_type_hint=return_type_hint,
            user_globals=user_globals,
        )
        varargs_kind = resolved_decl.varargs.kind
        varargs_name = resolved_decl.varargs.param_name
        
        # Use builder to declare function with C ABI for interop with C code
        # pythoc functions must use C ABI so they can be called from C via function pointers
        from .builder import LLVMBuilder
        temp_builder = LLVMBuilder()
        func_info = getattr(getattr(func_state, 'wrapper', None), '_func_info', None)
        native_abi = func_info.native_abi if func_info is not None else None
        func_wrapper = temp_builder.declare_function(
            self.module, ast_node.name,
            [resolved_decl.param_type_hints[name] for name in resolved_decl.param_names],
            resolved_decl.return_type_hint,
            var_arg=resolved_decl.has_llvm_varargs,
            existing_func=existing_func,
            native_abi=native_abi,
        )
        logger.debug(f"After declare_function: ir_function.args types={[a.type for a in func_wrapper.ir_function.args]}")
        logger.debug(f"param_coercion_info={func_wrapper.param_coercion_info}")
        llvm_function = func_wrapper.ir_function
        sret_info = func_wrapper.sret_info

        # Apply user-requested linkage (internal / weak_odr / linkonce_odr)
        # to the definition. Cross-module declarations keep the default
        # external linkage; only the definition's linkage controls how the
        # symbol is emitted into the object file.
        if func_info is not None:
            from .ir_helpers import llvm_symbol_prefix
            llvm_function.linkage = llvm_symbol_prefix(func_info.linkage, func_info.visibility)
            from .llvm_extensions import _add_function_attributes
            _add_function_attributes(llvm_function, func_info.fn_attrs)
        
        if config._opt_size:
            llvm_function.attributes.add('optsize')
            if config._opt_size == 2:
                llvm_function.attributes.add('minsize')
        frame_policy = config._frame_pointer
        if frame_policy is not None:
            if frame_policy not in ('none', 'non-leaf', 'all'):
                logger.error(f"Invalid frame pointer policy {frame_policy!r}",
                             node=ast_node, exc_type=ValueError)
            from .llvm_extensions import _NativeFunctionAttributes
            llvm_function.attributes = _NativeFunctionAttributes(
                llvm_function.attributes, {'frame-pointer': frame_policy})

        # Set parameter names (user parameters only, sret is handled internally)
        for i, param_name in enumerate(resolved_decl.param_names):
            func_wrapper.get_user_arg(i).name = param_name
        
        visitor = LLVMIRVisitor(
            module=self.module,
            builder=None,
            struct_types=None,
            compiler=self,
            user_globals=user_globals,
        )
        visitor.expansion_names.reserve_ast(ast_node)

        normal_param_hints = {}
        for arg in ast_node.args.args:
            if arg.arg in resolved_decl.param_type_hints:
                normal_param_hints[arg.arg] = resolved_decl.param_type_hints[arg.arg]

        varargs_info = None
        if varargs_name is not None:
            varargs_info = {
                'kind': varargs_kind,
                'name': varargs_name,
                'parsed_type': resolved_decl.varargs.parsed_type,
                'num_normal_params': len(ast_node.args.args),
                'va_list': None,
            }

        # Set up long-lived binding state and this compilation's active frame.
        if func_state is None:
            from .context import FunctionBindingState
            from .session import CompileSession
            func_state = FunctionBindingState(
                group_key=group_key,
                session=CompileSession.current(),
            )
        from .context import ActiveCompileFrame
        compile_frame = ActiveCompileFrame(
            current_function=llvm_function,
            function_name=ast_node.name,
            return_type_hint=resolved_decl.return_type_hint,
            native_abi=native_abi,
            param_type_hints=normal_param_hints,
            sret_info=sret_info,
            param_coercion_info=func_wrapper.param_coercion_info or {},
            varargs_info=varargs_info,
            source_file=source[0],
            line_offset=source[1],
        )
        visitor.func_state = compile_frame
        visitor.binding_state = func_state
        # Back-pointer so the compile callback can harvest per-compile
        # results (e.g. compile_frame.effect_usage) after this returns.
        func_state.active_frame = compile_frame
        visitor.current_function = llvm_function
        visitor.current_group_key = group_key  # For dependency tracking at call time
        
        # Create entry block
        entry_block = llvm_function.append_basic_block('entry')
        from .builder import LLVMBuilder
        ir_builder = ir.IRBuilder(entry_block)
        real_builder = LLVMBuilder(ir_builder)

        # Reset scoped label tracking for this function
        visitor.scope_manager.reset_label_tracking()

        # Set ABI context for struct returns
        real_builder.set_return_abi_context(
            llvm_function, compile_frame.sret_info,
            return_coercion=func_wrapper.return_coercion,
        )

        # Create ControlFlowBuilder wrapping real_builder and set as visitor.builder
        # This must happen before parameter initialization which uses visitor.builder
        from .ast_visitor.control_flow_builder import ControlFlowBuilder
        visitor.builder = ControlFlowBuilder(real_builder, visitor, original_name or ast_node.name)

        # Attach DWARF debug metadata when requested.
        debug_builder = None
        subprogram = None
        line_offset = 0
        if config.debug_info:
            debug_builder = self._get_debug_info(compile_frame.source_file or '<unknown>')
            if debug_builder is not None:
                line_offset = compile_frame.line_offset
                func_line = line_offset + ast_node.lineno
                display_name = original_name or ast_node.name
                subprogram = debug_builder.get_subprogram(
                    display_name, llvm_function, func_line
                )
                visitor.builder.set_debug_info(subprogram, line_offset)

        # Initialize parameters - they will be registered in variable registry
        # For struct varargs, we also initialize the expanded parameters AND create a struct
        normal_param_count = len(ast_node.args.args)
        from .context import VariableInfo
        from .valueref import wrap_value

        # Collect parameter VariableInfos in LLVM argument order so that the
        # DISubroutineType can be finalized with real PC types.
        param_var_infos: List[VariableInfo] = []
        
        def create_parameter_storage(index, name, type_hint):
            llvm_type = func_wrapper.get_user_arg_type(index)
            slot = visitor._create_alloca_in_entry(llvm_type, f"{name}_addr")
            func_wrapper.initialize_user_arg(index, visitor.builder, slot, type_hint)
            return slot

        for i in range(normal_param_count):
            arg = ast_node.args.args[i]
            param_name = arg.arg
            type_hint = resolved_decl.param_type_hints.get(param_name)
            alloca = create_parameter_storage(i, param_name, type_hint)

            value_ref = wrap_value(
                alloca,
                kind='address',
                type_hint=type_hint,
                address=alloca
            )
            
            var_info = VariableInfo(
                name=param_name,
                value_ref=value_ref,
                alloca=alloca,
                source="parameter",
                is_parameter=True,
                is_mutable=True,
                line_number=arg.lineno,
                column=getattr(arg, 'col_offset', None),
                parameter_index=i + 1,
            )
            visitor.scope_manager.declare_variable(var_info, allow_shadow=True)
            param_var_infos.append(var_info)
            
        
        # For typed varargs (*args: T), register the args parameter.
        # It is a single LLVM parameter of type T (after normal params).
        if resolved_decl.varargs.is_typed:
            varargs_type_hint = resolved_decl.varargs.parsed_type
            varargs_param_idx = normal_param_count
            varargs_alloca = create_parameter_storage(
                varargs_param_idx, varargs_name, varargs_type_hint,
            )

            varargs_value_ref = wrap_value(
                varargs_alloca,
                kind='address',
                type_hint=varargs_type_hint,
                address=varargs_alloca,
            )
            varargs_var_info = VariableInfo(
                name=varargs_name,
                value_ref=varargs_value_ref,
                alloca=varargs_alloca,
                source="parameter",
                is_parameter=True,
                is_mutable=False,
                line_number=ast_node.lineno,
                column=0,
                parameter_index=normal_param_count + 1,
            )
            visitor.scope_manager.declare_variable(varargs_var_info, allow_shadow=True)
            param_var_infos.append(varargs_var_info)
        
        # For typed **kwargs (**kwargs: T), register the kwargs parameter.
        # It is the last LLVM parameter (after normal params and varargs).
        if resolved_decl.kwargs and resolved_decl.kwargs.is_typed:
            kwargs_name = resolved_decl.kwargs.param_name
            kwargs_type_hint = resolved_decl.kwargs.parsed_type
            # Parameter index: normal params + 1 (varargs param) if present
            vararg_count = 1 if resolved_decl.varargs.is_typed else 0
            kwargs_param_idx = normal_param_count + vararg_count
            kwargs_alloca = create_parameter_storage(
                kwargs_param_idx, kwargs_name, kwargs_type_hint,
            )

            kwargs_value_ref = wrap_value(
                kwargs_alloca,
                kind='address',
                type_hint=kwargs_type_hint,
                address=kwargs_alloca,
            )
            kwargs_var_info = VariableInfo(
                name=kwargs_name,
                value_ref=kwargs_value_ref,
                alloca=kwargs_alloca,
                source="parameter",
                is_parameter=True,
                is_mutable=False,
                line_number=ast_node.lineno,
                column=0,
                parameter_index=normal_param_count + vararg_count + 1,
            )
            visitor.scope_manager.declare_variable(kwargs_var_info, allow_shadow=True)
            param_var_infos.append(kwargs_var_info)

        # Finalize the subroutine type now that parameter types are known.
        if config.debug_info and debug_builder is not None and subprogram is not None:
            debug_builder.finalize_subprogram_type(
                subprogram,
                resolved_decl.return_type_hint,
                param_var_infos,
            )

        # Initialize list to accumulate all inlined statements (via func_state)
        visitor._all_inlined_stmts = compile_frame.all_inlined_stmts

        # Emit LinearRegister events for linear parameters
        # This must happen after ControlFlowBuilder is created (visitor.builder)
        param_nodes = {arg.arg: arg for arg in ast_node.args.args}
        for arg in (ast_node.args.vararg, ast_node.args.kwarg):
            if arg is not None:
                param_nodes[arg.arg] = arg
        for var_info in param_var_infos:
            if visitor._is_linear_type(var_info.type_hint):
                visitor._init_linear_states(
                    var_info, var_info.type_hint, param_nodes[var_info.name], 'active')
        
        # Enter function-level scope in ScopeManager
        # This is the root scope for all defers in this function
        from .scope_manager import ScopeType
        visitor.scope_manager.enter_scope(ScopeType.FUNCTION)
        
        visitor._visit_stmt_list(ast_node.body)

        # Record fall-through defers before finalizing and checking ownership.
        # Explicit return/goto paths have already emitted their own defers.
        visitor.scope_manager.exit_scope(visitor.builder, node=ast_node)

        # Finalize CFG structure (no IR emission yet).
        # Connects fall-through CFG blocks to exit, computes loop headers.
        visitor.builder.finalize(return_type=resolved_decl.return_type_hint, function_node=ast_node)
        visitor.builder.dump_cfg()  # Uses logger.debug by default

        # CFG merge checks (and loop invariants).
        # Must happen before emit_ir() since IR doesn't exist yet.
        visitor.builder.run_cfg_linear_check(ast_node)

        # Check for unresolved scoped goto statements
        visitor.scope_manager.check_goto_consistency(ast_node)

        # Check for unexecuted deferred calls (should not happen if implementation is correct)
        from .builtin_entities.defer import check_defers_at_function_end
        check_defers_at_function_end(visitor, ast_node)

        # Replay PCIR -> actual LLVM IR
        # This must happen after all CFG analysis and scope checking.
        visitor.builder.emit_ir()

        # Emit DWARF local variable descriptors now that allocas are real values.
        if config.debug_info and debug_builder is not None and subprogram is not None:
            entry_block = llvm_function.entry_basic_block
            visitor.builder.position_at_start(entry_block)
            for var_info in visitor.scope_manager.get_function_variables():
                if var_info.alloca is None:
                    continue
                alloca = var_info.alloca
                if hasattr(alloca, 'resolve'):
                    alloca = alloca.resolve()
                var_line = (var_info.line_number or ast_node.lineno) + line_offset
                var_col = (var_info.column or 0) + 1
                location = debug_builder.get_location(subprogram, var_line, var_col)
                dilocal_var = debug_builder.declare_local(
                    subprogram,
                    var_info.name,
                    var_info.type_hint,
                    var_line,
                    var_col,
                    is_parameter=var_info.is_parameter,
                    arg_index=var_info.parameter_index,
                )
                debug_builder.emit_local_declare(
                    visitor.builder, alloca, dilocal_var, location
                )

        if getattr(func_state, 'wrapper', None) is not None:
            func_info = getattr(func_state.wrapper, '_func_info', None)
            if func_info is not None:
                func_info.llvm_function = llvm_function
                func_info.is_compiled = True

        self.compiled_functions.append(llvm_function)
        return llvm_function
    
    def _parse_type_annotation(self, annotation):
        """Parse type annotation and return corresponding LLVM type
        
        Uses TypeResolver for unified type parsing.
        """
        type_resolver = TypeResolver(self.module.context, user_globals=self.user_globals)
        return type_resolver.annotation_to_llvm_type(annotation)
    
    def get_ir(self) -> str:
        """Return LLVM IR as text, preferring the optimized version if present."""
        if self._optimization_level is not None and self._optimized_ir is None:
            # Native emission consumes its ModuleRef. Rebuild the pre-emission
            # view only if a caller subsequently asks to inspect it.
            with self.native_scope():
                self.optimize_module(self._optimization_level)
        if self._optimized_ir is not None:
            return self._optimized_ir
        if self.module is None:
            return ""
        return self.get_unoptimized_ir()

    def get_unoptimized_ir(self):
        from llvmlite.ir.values import _escape_string

        assembly = getattr(self.module, '_pc_module_asm', ())
        return render_native_module(self.module) + ''.join(
            f'\nmodule asm "{_escape_string(text)}"\n' for text in assembly)

    def save_ir_to_file(self, filename: str):
        """Save the LLVM IR to a file (optimized version if available)"""
        if self.module is not None:
            Path(filename).write_text(self.get_ir(), encoding='utf-8')
    
    @contextmanager
    def _native_module(self, source, level=None, *, emit_object=False):
        with ExitStack() as resources:
            try:
                native = resources.enter_context(
                    native_module(source, level, emit_object=emit_object))
            except RuntimeError as error:
                from tempfile import NamedTemporaryFile
                try:
                    with NamedTemporaryFile(mode='w', encoding='utf-8', suffix='.ll',
                                            prefix='pythoc_error_', delete=False) as dump:
                        dump.write(source)
                    detail = f"Module IR written to: {dump.name}"
                except OSError as write_error:
                    detail = f"Failed to write IR: {write_error}"
                logger.error(f"LLVM module preparation failed: {error}\n{detail}",
                             node=logger.current_location())
            yield native

    def verify_module(self) -> bool:
        """Verify the unoptimized module."""
        if self.module is None:
            return False
        with self._native_module(self.get_unoptimized_ir()):
            return True

    def optimize_module(self, optimization_level: int = 2):
        """Materialize optimized IR text for inspection."""
        if self.module is None:
            return
        _validate_level(optimization_level)
        with self._native_module(self.get_unoptimized_ir(), optimization_level) as (module, _):
            self._optimized_ir = str(module)
            self._optimization_level = optimization_level

    def compile_to_object(self, filename: str, *, optimization_level=None,
                          ir_file=None, unopt_ir_file=None):
        """Optimize and emit one object, optionally saving both IR views."""
        if self.module is None:
            logger.error("No module to compile", node=logger.current_location())

        # A standalone caller can explicitly optimize before asking for an object.
        text = None
        if optimization_level is None:
            optimization_level = self._optimization_level
            text = self._optimized_ir
        source = self.get_unoptimized_ir() if text is None else text
        if unopt_ir_file is not None:
            raw = source if text is None else self.get_unoptimized_ir()
            Path(unopt_ir_file).write_text(raw, encoding='utf-8')
        emitter = self._native_options['_object_emitter']
        run_level = optimization_level if text is None else None
        with self._native_module(source, run_level,
                                 emit_object=emitter is None) as (module, machine):
            if ir_file is not None or emitter is not None:
                text = source if run_level is None else str(module)
            if ir_file is not None:
                Path(ir_file).write_text(text, encoding='utf-8')
            if emitter is None:
                Path(filename).write_bytes(machine.emit_object(module))
            else:
                emitter.emit(text, filename)
        self._optimization_level = optimization_level
        self._optimized_ir = text if optimization_level is not None else None
    
    def compile_to_executable(self, output_name: str, obj_file: str):
        """
        Link object file to create an executable binary.
        
        Note: This method expects the object file to already exist (generated by @compile decorator).
        It does NOT compile the module itself - that should be done by the decorator.
        
        Args:
            output_name: Path to output executable
            obj_file: Path to existing object file to link
        """
        if self.module is None:
            raise RuntimeError("No module to compile")
        
        import os
        from .utils.build_utils import link_executable
        
        # Verify object file exists
        if not os.path.exists(obj_file):
            raise RuntimeError(
                f"Object file not found: {obj_file}\n"
                f"Make sure the @compile decorator has been executed before calling compile_to_executable()."
            )
        
        # Use the unified link_executable function
        link_executable([obj_file], output_name)
        return True
