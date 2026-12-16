"""
Control Flow Builder - Wrapper around a backend Builder with CFG tracking and PCIR recording.

Design (PCIR = Per-block Captured IR):
- During the AST visitor walk (build phase), ALL builder calls are recorded
  as PCIR instructions. No backend instructions are emitted.
- Control-flow methods (branch, cbranch, ret, etc.) update CFG state AND
  record PCIR instructions.
- create_block() returns SentinelBlock placeholders.
- After the CFG is fully built, emit_ir() replays PCIR to emit backend instructions.

Key benefits:
- Full separation of CFG construction from IR emission
- Forward goto becomes trivial (append PCIR, no save/restore)
- Dead block elimination can happen before IR emission
"""

from collections import deque
from typing import Optional, Dict, List, Tuple, Any, TYPE_CHECKING
from dataclasses import dataclass, field
import ast

from ..cfg import CFG, CFGBlock, CFGEdge
from ..cfg.linear_checker import (
    LinearSnapshot,
    LinearRegister,
    LinearTransition,
    LinearEvent,
)
from ..logger import logger
from ..source import ast_location
from .pcir import (
    VReg, VRegPhi, VRegSwitch, SentinelBlock, PCIRInst,
    resolve_arg,
)

if TYPE_CHECKING:
    from .base import LLVMIRVisitor
    from ..builder import AbstractBuilder


class _TerminatedExpression(Exception):
    """An expression has no continuation in the CFG."""


@dataclass
class PendingGoto:
    """A forward goto reference waiting to be resolved.

    Attributes:
        block: The continuation of the goto, or None if a defer terminates it.
        label_name: Target label name
        goto_scope_depth: Scope depth when goto was issued
        defer_snapshot: List of (depth, callable_obj, func_ref, args, node) tuples
        node: AST node for error reporting
        is_goto_end: True if this is goto_end, False if goto
        visible_parent_depths: Set of parent_depth values where sibling/uncle
                               labels would be visible from the goto site
        emitted_to_depth: Defers with depth > this have been emitted.
                          Initialized to goto_scope_depth, decremented as scopes exit.
    """
    block: object
    label_name: str
    goto_scope_depth: int
    defer_snapshot: List  # List of (depth, callable_obj, func_ref, args, node)
    node: ast.AST
    is_goto_end: bool
    visible_parent_depths: set = field(default_factory=set)
    emitted_to_depth: int = field(default=None)

    def __post_init__(self):
        if self.emitted_to_depth is None:
            # Initially, no defers have been emitted
            # We'll emit defers for depth > emitted_to_depth
            # Start with goto_scope_depth + 1 so nothing is emitted yet
            self.emitted_to_depth = self.goto_scope_depth + 1


def capture_constant_expression(visitor, lower):
    """Lower an expression in an isolated CFG and read its pure value facts."""
    from .constant_propagation import constant_region_values

    parent = visitor.builder
    enclosing = visitor._get_cf_builder()
    capture = ControlFlowBuilder(enclosing._real_builder if enclosing else parent, visitor)
    if enclosing:
        # A block address in a constant expression still names an enclosing block.
        capture._block_address_symbols = enclosing._block_address_symbols
    visitor.builder = capture
    try:
        value = lower()
    finally:
        visitor.builder = parent

    constants = constant_region_values(capture._real_builder, capture.cfg, capture.current_block_id)
    if constants is not None and enclosing:
        enclosing._block_address_sites.extend(
            (enclosing.current_block_id, name, node)
            for _, name, node in capture._block_address_sites
        )
    return value, constants


class ControlFlowBuilder:
    """Wrapper around a backend Builder with CFG tracking and PCIR recording.

    Build phase (before finalize()):
    - __getattr__ returns a recorder function that creates PCIRInst + VReg
    - Control-flow methods update CFG state AND record PCIR
    - create_block() returns SentinelBlock placeholders
    - No backend instructions are emitted

    Replay phase (emit_ir()):
    - Creates backend blocks for each CFG block
    - Replays PCIR instructions block by block
    - Resolves VRegs to backend values
    - Patches unterminated blocks

    Usage:
        cf = ControlFlowBuilder(real_builder, visitor, func_name)
        visitor.builder = cf
        # ... visit AST body (records PCIR, builds CFG) ...
        cf.finalize()   # Finalize CFG structure
        cf.emit_ir()    # Replay PCIR through the Builder
    """

    def __init__(self, real_builder: "AbstractBuilder", visitor: "LLVMIRVisitor", func_name: str = ""):
        self._real_builder = real_builder
        self._visitor = visitor
        self._func_name = func_name or "unknown"
        self._finalized = False
        self._emitted = False

        # Per-function VReg ID counter (ids only need to be unique within
        # one function compilation)
        self._next_vreg_id = 0

        # CFG data structure
        self._cfg = CFG(func_name=self._func_name)

        # Create entry block in CFG
        self._entry_block = self._cfg.add_block()
        self._cfg.entry_id = self._entry_block.id

        # Create virtual exit block in CFG
        self._exit_block = self._cfg.add_block()
        self._cfg.exit_id = self._exit_block.id

        # Current block in CFG
        self._current_block_id = self._entry_block.id

        # Map CFGBlock ID -> SentinelBlock (build phase) or backend block (replay phase)
        self._block_map: Dict[int, Any] = {}

        # Create sentinel for entry block
        entry_sentinel = SentinelBlock(self._entry_block.id, "entry")
        self._block_map[self._entry_block.id] = entry_sentinel

        self._entry_backend_block = real_builder.block if real_builder is not None else None

        # Store the block label names for creating real blocks during replay
        self._block_labels: Dict[int, str] = {self._entry_block.id: "entry"}

        # Track if current CFG block is terminated
        self._terminated: Dict[int, bool] = {self._entry_block.id: False}

        self._required_unreachable: Dict[int, Tuple[str, ast.AST]] = {}
        self._block_address_sites: List[Tuple[int, str, ast.Call]] = []
        self._block_address_symbols = {}
        self._rejected_generator_filters: Dict[int, ast.AST] = {}

        # Pending forward gotos (opaque objects with .block, .label_name, etc.)
        self._pending_gotos: List[Any] = []

        # Track insertion mode for position_at_start vs position_at_end
        # When _insert_at_start is True, PCIR instructions are inserted at
        # _insert_idx instead of appended (for _create_alloca_in_entry pattern)
        self._insert_at_start: bool = False
        self._insert_idx: int = 0
        # Per-block watermark: tracks how many instructions have been inserted
        # at the start of each block. When position_at_start is called again,
        # new instructions go after the watermark (not at index 0).
        self._start_watermark: Dict[int, int] = {}

        # DWARF debug info state for replay.
        self._debug_subprogram = None
        self._debug_line_offset = 0

    def set_debug_info(self, subprogram, line_offset: int = 0):
        """Set the DISubprogram and source line offset for DILocation replay."""
        self._debug_subprogram = subprogram
        self._debug_line_offset = line_offset

    def _alloc_vreg_id(self) -> int:
        """Allocate the next VReg ID for this function compilation."""
        vid = self._next_vreg_id
        self._next_vreg_id += 1
        return vid

    def __getattr__(self, name):
        """Record PCIR instruction instead of delegating to real builder.

        During build phase: returns a recorder function.
        After emit_ir: delegates to real builder for post-emission operations.
        """
        if self._emitted:
            # After emission, delegate to real builder
            return getattr(self._real_builder, name)

        return lambda *args, **kwargs: self._record_instruction(name, *args, **kwargs)

    def _record_instruction(self, op, *args, **kwargs):
        folded = self._real_builder.fold_constant(op, args, kwargs)
        if folded is not None:
            return folded
        result_type = self._real_builder.infer_result_type(
            op, args, kwargs, module=getattr(self._visitor, 'module', None),
        )
        result = None if result_type is None else VReg(result_type, id=self._alloc_vreg_id())
        self._append_pcir(PCIRInst(op, args, kwargs, result))
        return result

    def alloca_in_entry(self, typ, name):
        block = self.block
        self.position_at_start(self.entry_block)
        place = self.alloca(typ, name=name)
        self.position_at_end(block)
        return place

    def aggregate_value(self, pc_type, values, node, context):
        return self._real_builder.aggregate_value(pc_type, values, node, context, emitter=self)

    def union_value(self, pc_type, member, name, node, context, constant_only):
        return self._real_builder.union_value(
            pc_type, member, name, node, context, constant_only, emitter=self,
        )

    def vector_value(self, pc_type, lanes, context):
        return self._real_builder.vector_value(pc_type, lanes, context, emitter=self)

    def is_link_time_constant(self, value):
        return self._real_builder.is_link_time_constant(value)

    def convert_float(self, value, target, **options):
        return self._real_builder.convert_float(value, target, emitter=self, **options)

    def _append_pcir(self, inst: PCIRInst):
        """Append a PCIR instruction to the current block.

        Respects _insert_at_start mode for position_at_start semantics
        (used by _create_alloca_in_entry to insert allocas at the beginning).
        Tracks per-block watermark so subsequent position_at_start calls
        insert after previously-inserted-at-start instructions.
        """
        if inst.node is None and self._visitor is not None:
            inst.node = getattr(self._visitor, '_current_node', None)

        cfg_block = self._cfg.blocks[self._current_block_id]
        if self._insert_at_start:
            cfg_block.pcir.insert(self._insert_idx, inst)
            self._insert_idx += 1
            # Update watermark for this block
            self._start_watermark[self._current_block_id] = self._insert_idx
        else:
            cfg_block.pcir.append(inst)

    @property
    def cfg(self) -> CFG:
        return self._cfg

    @property
    def block(self):
        """Get the current block (SentinelBlock during build, ir.Block after emit)."""
        if self._emitted:
            return self._real_builder.block
        return self._block_map.get(self._current_block_id)

    @property
    def current_block(self):
        """Get the current block."""
        if self._emitted:
            return self._real_builder.block
        return self._block_map.get(self._current_block_id)

    @property
    def current_block_id(self) -> int:
        return self._current_block_id

    def is_terminated(self) -> bool:
        """Check if current block is already terminated."""
        if self._emitted:
            cfg_terminated = self._terminated.get(self._current_block_id, False)
            return cfg_terminated or self._real_builder.is_terminated()
        return self._terminated.get(self._current_block_id, False)

    def lower_expression(self, lower, *args):
        """Lower an expression and unwind if it closes its continuation."""
        # Compile-time label discovery can start with a closed block.
        entered_open = not self.is_terminated()
        result = lower(*args)
        if entered_open and self.is_terminated():
            raise _TerminatedExpression
        return result

    def create_block(self, name: str):
        """Create a new basic block.

        During build phase: creates CFGBlock + SentinelBlock.
        Returns SentinelBlock (has _cfg_block_id and name attributes).
        """
        # Create CFG block
        cfg_block = self._cfg.add_block()
        self._terminated[cfg_block.id] = False

        # Create sentinel block (placeholder for real ir.Block)
        label = self._visitor.get_next_label(name)
        sentinel = SentinelBlock(cfg_block.id, label)
        self._block_map[cfg_block.id] = sentinel
        self._block_labels[cfg_block.id] = label

        logger.debug(f"CFG: create_block '{name}' -> CFGBlock({cfg_block.id}), label={label}")

        return sentinel

    def _get_cfg_block_id(self, block) -> int:
        """Get CFG block ID for a block (SentinelBlock or ir.Block)."""
        if isinstance(block, SentinelBlock):
            return block._cfg_block_id
        if block is not None and block is self._entry_backend_block:
            return self._entry_block.id
        for cfg_id, mapped_block in self._block_map.items():
            if mapped_block is block:
                return cfg_id
        raise ValueError(f"Block {getattr(block, 'name', block)} not found in CFG")

    def position_at_end(self, block):
        """Position at the end of the given block.

        During build phase: only updates CFG current block tracking.
        After emit: delegates to real builder.
        """
        if self._emitted:
            cfg_block_id = self._get_cfg_block_id(block)
            self._current_block_id = cfg_block_id
            self._real_builder.position_at_end(block)
            return

        if not self._finalized:
            cfg_block_id = self._get_cfg_block_id(block)
            self._current_block_id = cfg_block_id
            # Switch back to append mode
            self._insert_at_start = False
            logger.debug(f"CFG: position_at_end CFGBlock({cfg_block_id})")

    def position_at_start(self, block):
        """Position at the start of the given block.

        During build phase: updates CFG current block tracking and enables
        insert-at-start mode for subsequent PCIR instructions.
        Uses per-block watermark so repeated calls insert after previously
        inserted-at-start instructions (e.g., allocas before va_start).
        After emit: delegates to real builder.
        """
        if self._emitted:
            self._real_builder.position_at_start(block)
            return

        cfg_block_id = self._get_cfg_block_id(block)
        self._current_block_id = cfg_block_id
        # Enable insert-at-start mode: subsequent PCIR goes after the watermark
        self._insert_at_start = True
        self._insert_idx = self._start_watermark.get(cfg_block_id, 0)

    def branch(self, target, kind='sequential'):
        """Record an unconditional branch (CFG + PCIR).

        Args:
            target: Target block (SentinelBlock or ir.Block)
            kind: Edge kind for CFG ('sequential', 'break', 'continue', 'goto', 'goto_end')
        """
        self._record_branch(target, kind, None)

    def _record_branch(self, target, kind, node):
        src_id = self._current_block_id
        dst_id = self._get_cfg_block_id(target)

        # Add edge to CFG
        self._cfg.add_edge(src_id, dst_id, kind=kind)
        self._terminated[src_id] = True

        # Record PCIR
        self._append_pcir(PCIRInst(op='branch', args=(target,), kwargs={}, node=node))

        logger.debug(f"CFG: branch {src_id} -> {dst_id} [{kind}]")

    def _block_entry_address(self, name: str, node: ast.Call, require_entry: bool):
        """Reserve a block symbol for an address used before its declaration."""
        if require_entry:
            self._block_address_sites.append((self._current_block_id, name, node))
        if name not in self._block_address_symbols:
            block, constant = self._real_builder.reserve_block_address(f"label.address.{name}")
            self._block_address_symbols[name] = (block, constant, node)
        return self._block_address_symbols[name][1]

    def _resolve_address_symbols(self):
        addresses = {}
        for name, (_, _, node) in self._block_address_symbols.items():
            entry = self._visitor.scope_manager._named_label_entry(name)
            if entry is None:
                logger.error(f"Unknown addressable label {name!r}", node=node,
                             exc_type=SyntaxError)
            addresses[name] = self._get_cfg_block_id(entry)
        return addresses

    def _check_block_address_entries(self, addresses):
        if not self._block_address_sites:
            return
        reachable_without_label = {}
        live = self._cfg.get_reachable_blocks()
        for block, name, node in self._block_address_sites:
            if name not in reachable_without_label:
                reachable_without_label[name] = self._cfg.get_reachable_blocks(
                    excluding=addresses[name])
            if block in live and block in reachable_without_label[name]:
                logger.error(f"Label {name!r} must be entered before taking its address",
                             node=node, exc_type=SyntaxError)

    def cbranch(self, condition, true_block, false_block):
        """Record a conditional branch (CFG + PCIR)."""
        src_id = self._current_block_id
        true_id = self._get_cfg_block_id(true_block)
        false_id = self._get_cfg_block_id(false_block)

        # Add edges to CFG
        self._cfg.add_edge(src_id, true_id, kind='branch_true')
        self._cfg.add_edge(src_id, false_id, kind='branch_false')
        self._terminated[src_id] = True

        # Record PCIR
        self._append_pcir(PCIRInst(op='cbranch', args=(condition, true_block, false_block), kwargs={}))

        logger.debug(f"CFG: cbranch {src_id} -> T:{true_id}, F:{false_id}")

    def indirect_branch(self, address, destinations):
        source = self._current_block_id
        for target in destinations:
            self._cfg.add_edge(source, self._get_cfg_block_id(target), kind='goto')
        self._terminated[source] = True
        self._append_pcir(PCIRInst('indirect_branch', (address, destinations)))

    def branch_inline_asm(self, assembly, constraints, args, *, fallthrough, targets,
                          **options):
        source = self._current_block_id
        self._cfg.add_edge(source, self._get_cfg_block_id(fallthrough), kind='sequential')
        for target in targets:
            self._cfg.add_edge(source, self._get_cfg_block_id(target), kind='goto')
        self._terminated[source] = True
        return self._record_instruction(
            'call_inline_asm', assembly, constraints, args,
            fallthrough=fallthrough, targets=targets, **options,
        )

    def unreachable(self):
        """Record an unreachable instruction."""
        self._record_terminal('unreachable')

    def trap(self):
        """Record a runtime trap with no successor."""
        self._record_terminal('trap')

    def _record_terminal(self, op):
        if not self._finalized:
            self.mark_terminated()
            logger.debug(f"CFG: {op} at CFGBlock({self._current_block_id})")

        self._append_pcir(PCIRInst(op=op, args=(), kwargs={}))

    def require_unreachable(self, message: str, node: ast.AST):
        """Reject a reachable path here after all forward edges are resolved."""
        self._required_unreachable[self._current_block_id] = (message, node)
        self.unreachable()

    def check_void_return(self, value, node: ast.AST) -> bool:
        """Allow a return expression only if it produces no value."""
        from ..builtin_entities.types import void

        if value.type_hint is void:
            return True
        self.require_unreachable("Void function cannot return a value", node)
        return False

    def record_rejected_generator_filter(self, node):
        self._rejected_generator_filters[self._current_block_id] = node

    def _reachable_path_note(self, block_id, reachable, node):
        """Find a source decision on an entry-to-rejection CFG path."""
        frame = self._visitor.func_state
        source = (frame.source_file, frame.line_offset)
        primary = ast_location(node, source)
        pending = deque([block_id])
        seen = {block_id}
        nearest_branch = None
        while pending:
            current = pending.popleft()
            folded = self._rejected_generator_filters.get(current)
            location = ast_location(folded, source)
            if location is not None and location != primary:
                return f'{location}: this generator filter evaluates to false'
            for edge in self._cfg.get_predecessors(current):
                predecessor = edge.source_id
                if predecessor not in reachable:
                    continue
                instructions = self._cfg.blocks[predecessor].pcir
                if instructions:
                    origin = instructions[-1].node
                    if isinstance(origin, (ast.If, ast.While, ast.IfExp)):
                        origin = origin.test
                    location = ast_location(origin, source)
                    if location is not None and location != primary:
                        if getattr(origin, '_pc_producer_return', False):
                            return f'{location}: the producer can return on a path to this point'
                        if edge.kind == 'branch_false' and getattr(origin, '_pc_generator_filter', False):
                            return f'{location}: this generator filter can reject a value on a path to this point'
                        if nearest_branch is None and edge.kind in ('branch_true', 'branch_false'):
                            taken = 'true' if edge.kind == 'branch_true' else 'false'
                            nearest_branch = f'{location}: the {taken} branch can reach this point'
                if predecessor not in seen:
                    seen.add(predecessor)
                    pending.append(predecessor)
        return nearest_branch

    def switch(self, value, default_block):
        """Record a switch instruction (CFG + PCIR).

        Returns VRegSwitch for adding cases.
        """
        src_id = self._current_block_id
        default_id = self._get_cfg_block_id(default_block)

        # Add default edge to CFG
        self._cfg.add_edge(src_id, default_id, kind='sequential')
        self._terminated[src_id] = True

        # Create VRegSwitch for case tracking
        current_sentinel = self._block_map.get(src_id)
        vswitch = VRegSwitch(current_sentinel, id=self._alloc_vreg_id())

        # Record PCIR
        self._append_pcir(PCIRInst(op='switch', args=(value, default_block), kwargs={}, result=vswitch))

        logger.debug(f"CFG: switch at {src_id}, default -> {default_id}")

        return vswitch

    def ret(self, value):
        """Record a return instruction with CFG tracking."""
        if not self._finalized:
            self.mark_return()

        self._append_pcir(PCIRInst(op='ret', args=(value,), kwargs={}))

    def ret_void(self):
        """Record a void return instruction with CFG tracking."""
        if not self._finalized:
            self.mark_return()

        self._append_pcir(PCIRInst(op='ret_void', args=(), kwargs={}))

    def phi(self, typ, name: str = ""):
        """Record a PHI node. Returns VRegPhi for add_incoming calls."""
        vphi = VRegPhi(typ, id=self._alloc_vreg_id())

        self._append_pcir(PCIRInst(op='phi', args=(typ,), kwargs={'name': name}, result=vphi))

        return vphi

    def select(self, cond, lhs, rhs, name: str = ""):
        return self._record_instruction('select', cond, lhs, rhs, name=name)

    def add_switch_case(self, switch_instr, value, block):
        """Add a case to a switch instruction.

        Works with both VRegSwitch (build phase) and ir.SwitchInstr (post-emit).
        """
        if isinstance(switch_instr, VRegSwitch):
            # Build phase: find source block via VRegSwitch's parent sentinel
            src_sentinel = switch_instr._parent_sentinel
            if src_sentinel is not None:
                src_id = src_sentinel._cfg_block_id
                dst_id = self._get_cfg_block_id(block)
                self._cfg.add_edge(src_id, dst_id, kind='branch_true')
                logger.debug(f"CFG: switch case {src_id} -> {dst_id}")

            # Record case in VRegSwitch for replay
            switch_instr.add_case(value, block)
        else:
            # Post-emit: use real switch instruction
            src_id = None
            for cfg_id, ir_block in self._block_map.items():
                if ir_block is switch_instr.parent:
                    src_id = cfg_id
                    break

            if src_id is not None:
                dst_id = self._get_cfg_block_id(block)
                self._cfg.add_edge(src_id, dst_id, kind='branch_true')
                logger.debug(f"CFG: switch case {src_id} -> {dst_id}")

            self._real_builder.add_switch_case(switch_instr, value, block)

    def add_stmt(self, stmt: ast.stmt):
        """Record an AST statement in the current CFG block."""
        cfg_block = self._cfg.blocks[self._current_block_id]
        cfg_block.stmts.append(stmt)

    # ========== Linear Event Recording Methods ==========

    def record_linear_register(self, var_id: int, var_name: str, path: Tuple[int, ...],
                               initial_state: str, node, type_hint):
        event = LinearRegister(var_id, var_name, path, initial_state, node, type_hint)
        self._add_linear_event(event)
        logger.debug(f"CFG: LinearRegister(id={var_id}, {var_name}, path={path}, initial={initial_state})")

    def record_linear_transition(self, var_id: int, var_name: str, path: Tuple[int, ...],
                                  old_state: str, new_state: str, node):
        event = LinearTransition(var_id, var_name, path, old_state, new_state, node)
        self._add_linear_event(event)
        logger.debug(f"CFG: LinearTransition(id={var_id}, {var_name}, path={path}, {old_state}->{new_state})")

    def _add_linear_event(self, event: LinearEvent):
        cfg_block = self._cfg.blocks[self._current_block_id]
        cfg_block.linear_events.append(event)

    def record_linear_copy(self, var_id, var_name, path, node):
        from ..cfg.linear_checker import LinearCopy
        self._add_linear_event(LinearCopy(var_id, var_name, path, node))

    def mark_return(self):
        """Mark current block as containing a return statement."""
        self._cfg.add_edge(self._current_block_id, self._exit_block.id, kind='return')
        self._cfg.return_blocks.append(self._current_block_id)
        self._terminated[self._current_block_id] = True
        logger.debug(f"CFG: return at CFGBlock({self._current_block_id}) -> exit({self._exit_block.id})")

    def mark_loop_back(self, target):
        """Mark a loop back edge."""
        src_id = self._current_block_id
        dst_id = self._get_cfg_block_id(target)

        for edge in reversed(self._cfg.get_successors(src_id)):
            if edge.target_id == dst_id:
                edge.kind = 'loop_back'
                break

        self._cfg.loop_headers.add(dst_id)
        logger.debug(f"CFG: loop_back {src_id} -> {dst_id}")

    def resume_recording_at(self, block):
        """Switch PCIR recording target to the given block, clearing its terminated flag.

        Returns a saved state tuple to pass to restore_recording().
        Used by scope_manager for forward-goto defer emission.
        """
        cfg_block_id = self._get_cfg_block_id(block)
        saved_block_id = self._current_block_id
        was_terminated = self._terminated.get(cfg_block_id, False)
        self._current_block_id = cfg_block_id
        self._terminated[cfg_block_id] = False
        return (saved_block_id, cfg_block_id, was_terminated)

    def restore_recording(self, saved):
        """Restore recording position from a resume_recording_at() return value."""
        saved_block_id, pending_block_id, was_terminated = saved
        self._terminated[pending_block_id] = was_terminated
        self._current_block_id = saved_block_id

    def mark_terminated(self, block=None):
        """Mark a block as terminated (e.g. for forward goto pending resolution).

        Args:
            block: Block to mark. If None, marks the current block.
        """
        if block is None:
            block_id = self._current_block_id
        else:
            block_id = self._get_cfg_block_id(block)
        self._terminated[block_id] = True

    def has_predecessors(self, block) -> bool:
        """Check if a block has any predecessor edges in the CFG."""
        block_id = self._get_cfg_block_id(block)
        return bool(self._cfg.get_predecessors(block_id))

    @property
    def entry_block(self):
        """Get the entry block (SentinelBlock during build, ir.Block after emit)."""
        return self._block_map.get(self._entry_block.id)

    # ========== Pending Forward Goto API ==========

    def register_pending_goto(self, pending=None, *, block=None, label_name=None,
                              goto_scope_depth=None, defer_snapshot=None,
                              node=None, is_goto_end=False,
                              visible_parent_depths=None):
        """Register a forward goto from current block. Marks block terminated.

        Callers should pass keyword arguments; the ``pending`` positional
        slot exists so that a pre-built ``PendingGoto`` can be inserted
        directly without re-constructing it.
        """
        if pending is None:
            pending = PendingGoto(
                block=block,
                label_name=label_name,
                goto_scope_depth=goto_scope_depth,
                defer_snapshot=defer_snapshot,
                node=node,
                is_goto_end=is_goto_end,
                visible_parent_depths=visible_parent_depths or set(),
            )
        self._pending_gotos.append(pending)
        self.mark_terminated()

    def emit_defers_for_pending_gotos(self, scope_depth, defer_executor):
        """Called during scope exit. Emit defers at scope_depth into each
        relevant pending goto block.

        For each pending goto whose goto_scope_depth >= scope_depth and
        emitted_to_depth > scope_depth, switch recording to the pending block,
        call defer_executor for matching defers, then restore recording.

        Args:
            scope_depth: The depth of the scope being exited.
            defer_executor: callable(callable_obj, func_ref, args, node) that
                            emits a single defer call (appends PCIR to current block).
        """
        if not self._pending_gotos:
            return

        for pending in self._pending_gotos:
            if pending.block is None:
                continue
            if pending.goto_scope_depth < scope_depth:
                continue
            if pending.emitted_to_depth <= scope_depth:
                continue

            defers_for_this_scope = [
                (callable_obj, func_ref, args, defer_node)
                for depth, callable_obj, func_ref, args, defer_node in pending.defer_snapshot
                if depth == scope_depth
            ]

            if not defers_for_this_scope:
                pending.emitted_to_depth = scope_depth
                continue

            logger.debug(f"CFG: emitting {len(defers_for_this_scope)} defers for pending goto "
                        f"'{pending.label_name}' at scope depth {scope_depth}")

            # Mark as emitted BEFORE executing (prevents re-entrant emission)
            pending.emitted_to_depth = scope_depth

            # Switch recording to pending block
            saved = self.resume_recording_at(pending.block)

            for callable_obj, func_ref, args, defer_node in defers_for_this_scope:
                defer_executor(callable_obj, func_ref, args, defer_node)

            # Update pending.block (defers may create new blocks via inlining)
            pending.block = None if self.is_terminated() else self.block

            # Restore recording position
            self.restore_recording(saved)

    def resolve_pending_gotos(self, label_name, target_block, target_parent_depth, defer_executor):
        """Resolve all pending gotos for label_name.

        Emits remaining defers + branch into each pending goto's block.

        Args:
            label_name: The label being defined.
            target_block: The begin_block of the label (branch target).
            target_parent_depth: The label's parent_scope_depth.
            defer_executor: callable(callable_obj, func_ref, args, node).
        """
        resolved = []

        for pending in self._pending_gotos:
            if pending.label_name != label_name:
                continue

            if pending.is_goto_end:
                logger.error(f"Internal error: forward goto_end to '{label_name}'",
                            node=pending.node)
                continue

            if pending.block is None:
                resolved.append(pending)
                continue

            # Switch recording to pending block
            saved = self.resume_recording_at(pending.block)

            # Emit defers that haven't been emitted yet
            defers_to_execute = [
                (callable_obj, func_ref, args, defer_node)
                for depth, callable_obj, func_ref, args, defer_node in pending.defer_snapshot
                if target_parent_depth < depth < pending.emitted_to_depth
            ]
            logger.debug(f"CFG: resolving forward goto '{pending.label_name}': "
                        f"executing {len(defers_to_execute)} defers "
                        f"(goto_scope={pending.goto_scope_depth}, "
                        f"target_parent={target_parent_depth}, "
                        f"emitted_to_depth={pending.emitted_to_depth})")

            for callable_obj, func_ref, args, defer_node in defers_to_execute:
                defer_executor(callable_obj, func_ref, args, defer_node)

            # Emit branch to target
            if not self.is_terminated():
                self._record_branch(target_block, 'goto', pending.node)

            # Restore recording position
            self.restore_recording(saved)

            resolved.append(pending)

        for item in resolved:
            self._pending_gotos.remove(item)

    def get_unresolved_pending_gotos(self):
        """Return list of unresolved pending gotos (for consistency check)."""
        return list(self._pending_gotos)

    def get_pending_gotos_for_label(self, label_name):
        """Return pending gotos targeting the given label (read-only query)."""
        return [p for p in self._pending_gotos if p.label_name == label_name]

    def reset_pending_gotos(self):
        """Clear pending gotos."""
        self._pending_gotos = []

    def finalize(self, return_type=None, function_node=None):
        """Finalize CFG construction.

        1. Connect fall-through CFG blocks to exit block
        2. Compute loop headers
        3. Set _finalized flag

        Does NOT emit any IR (that's emit_ir()'s job).
        """
        # For blocks without explicit terminator, connect to exit block.
        # Terminated blocks (e.g., those ending in unreachable) should not get a
        # fallthrough edge because they have no runtime successor.
        from ..builtin_entities.types import void
        needs_value = return_type is not None and return_type is not void
        reachable = self._cfg.get_reachable_blocks()
        for block_id, (message, node) in self._required_unreachable.items():
            if block_id in reachable:
                note = self._reachable_path_note(block_id, reachable, node)
                if note is not None:
                    message += f'\n  {note}'
                logger.error(message, node=node, exc_type=TypeError)
        for block_id in reachable:
            if block_id == self._exit_block.id:
                continue
            if self._terminated.get(block_id, False):
                continue
            successors = self._cfg.get_successors(block_id)
            if not successors:
                if needs_value:
                    from ..type_descriptor import format_type
                    block = self._cfg.get_block(block_id)
                    node = block.stmts[-1] if block.stmts else function_node
                    logger.error(f"{self._func_name}: reachable exit without a return value "
                                 f"of type {format_type(return_type)}", node=node, exc_type=TypeError)
                self._cfg.add_edge(block_id, self._exit_block.id, kind='fallthrough')
                logger.debug(f"CFG: fallthrough at CFGBlock({block_id}) -> exit({self._exit_block.id})")

        # Compute loop headers
        self._cfg.compute_loop_headers()

        self._finalized = True
        logger.debug(f"CFG finalized: {self._cfg}")

    def emit_ir(self):
        """Replay PCIR instructions through the backend Builder.

        Steps:
        1. Create backend blocks for each CFG block (except entry which exists)
        2. Build a mapping from CFG block ID -> real ir.Block
        3. Replay PCIR instructions in control-flow order
        4. Resolve VReg arguments and map results
        5. Replay PHI incoming edges and switch cases
        6. Patch unterminated blocks
        """
        assert self._finalized, "Must call finalize() before emit_ir()"
        assert not self._emitted, "emit_ir() already called"

        builder = self._real_builder
        real_block_map = {self._entry_block.id: self._entry_backend_block}

        addresses = self._resolve_address_symbols()
        self._check_block_address_entries(addresses)
        address_symbols = {block_id: self._block_address_symbols[name][0]
                           for name, block_id in addresses.items()}
        for block_id in sorted(self._cfg.blocks.keys()):
            if block_id == self._entry_block.id:
                continue
            if block_id == self._exit_block.id:
                continue
            real_block_map[block_id] = builder.append_block(
                self._block_labels[block_id], reserved=address_symbols.get(block_id),
            )

        # Step 2: Update block_map to point to real blocks
        self._block_map = real_block_map

        # Step 3: Replay PCIR instructions block by block
        # Definitions in dominating blocks must precede their uses.
        phi_nodes: List[Tuple[VRegPhi, Any]] = []  # (vphi, real_phi) pairs
        switch_nodes: List[Tuple[VRegSwitch, Any]] = []  # (vswitch, real_switch) pairs

        # A CFG block's replay usually stays inside its one real block, but
        # instructions whose lowering emits control flow (e.g. va_arg on the
        # emulated AArch64/Darwin ABI path) split it, leaving the block's
        # terminator in a *later* real block. Phi incoming edges reference the
        # CFG block as predecessor, so they must resolve to that final real
        # block (the one that actually branches to the phi's parent), while
        # branch/switch targets keep resolving to the block's entry real block.
        phi_pred_map = dict(real_block_map)
        from .constant_propagation import propagate_constants

        blocks = self._cfg.topological_order(include_unreachable=True)
        constants = propagate_constants(builder, self._cfg, blocks)
        replay = builder.prepare_pcir_replay(blocks)
        for cfg_block in blocks:
            block_id = cfg_block.id
            if block_id == self._exit_block.id:
                continue
            builder.position_at_end(real_block_map[block_id])

            for inst in cfg_block.pcir:
                if inst.result in constants:
                    inst.result.set_resolved(constants[inst.result])
                else:
                    self._replay_inst(inst, real_block_map, phi_nodes, switch_nodes, replay)

            phi_pred_map[block_id] = builder.block

        # Step 4: Replay PHI incoming edges
        for vphi, real_phi in phi_nodes:
            for value, block in vphi._incomings:
                resolved_value = resolve_arg(value, real_block_map)
                resolved_block = resolve_arg(block, phi_pred_map)
                builder.add_phi_incoming(real_phi, resolved_value, resolved_block)

        # Step 5: Replay switch cases
        for vswitch, real_switch in switch_nodes:
            for value, block in vswitch._cases:
                resolved_value = resolve_arg(value, real_block_map)
                resolved_block = resolve_arg(block, real_block_map)
                builder.add_switch_case(real_switch, resolved_value, resolved_block)

        for block in address_symbols.values():
            builder.preserve_block_entry(block)
        builder.finish_unterminated_blocks()

        self._emitted = True
        logger.debug(f"PCIR emit_ir completed for {self._func_name}")

    def _replay_inst(self, inst, block_map, phi_nodes, switch_nodes, replay):
        if self._debug_subprogram is not None:
            line = getattr(inst.node, 'lineno', None)
            column = getattr(inst.node, 'col_offset', 0) or 0
            self._real_builder.set_debug_location(
                self._debug_subprogram,
                None if line is None else line + self._debug_line_offset,
                column + 1,
            )
        resolved_args = tuple(resolve_arg(a, block_map) for a in inst.args)
        resolved_kwargs = {k: resolve_arg(v, block_map) for k, v in inst.kwargs.items()}
        result = replay(inst, resolved_args, resolved_kwargs)

        if inst.result is not None:
            inst.result.set_resolved(result)
            if isinstance(inst.result, VRegPhi):
                phi_nodes.append((inst.result, result))
            elif isinstance(inst.result, VRegSwitch):
                switch_nodes.append((inst.result, result))

    def run_cfg_linear_check(self, function_node, initial_snapshot: LinearSnapshot = None) -> bool:
        from ..cfg.linear_checker import LinearChecker

        if initial_snapshot is None:
            initial_snapshot = {}

        checker = LinearChecker()
        errors = checker.check(self._cfg, initial_snapshot)

        if errors:
            frame = self._visitor.func_state
            source = (frame.source_file, frame.line_offset)
            for err in errors:
                logger.error(f"CFG linear check: {err.format(source)}",
                             node=err.source_node or function_node)
            return False

        logger.debug(f"CFG linear check passed for {self._func_name}")
        return True

    def dump_cfg(self, level: int = 0, use_print: bool = False):
        lines = [f"\n=== CFG for {self._func_name} ==="]
        lines.append(f"Entry: B{self._cfg.entry_id}, Exit: B{self._cfg.exit_id}")
        lines.append(f"Blocks: {len(self._cfg.blocks)}, Edges: {len(self._cfg.edges)}")

        lines.append("\nBlocks:")
        for block_id in sorted(self._cfg.blocks.keys()):
            block = self._cfg.blocks[block_id]
            markers = []
            if block_id == self._cfg.entry_id:
                markers.append("entry")
            if block_id == self._cfg.exit_id:
                markers.append("exit")
            if block_id in self._cfg.loop_headers:
                markers.append("loop_header")
            if block_id in self._cfg.return_blocks:
                markers.append("return")

            marker_str = f" ({', '.join(markers)})" if markers else ""
            ir_block = self._block_map.get(block_id)
            ir_name = getattr(ir_block, 'name', '?')

            lines.append(f"  B{block_id}{marker_str} [IR: {ir_name}]:")

            if block.stmts:
                for stmt in block.stmts:
                    stmt_str = ast.unparse(stmt)[:60]
                    lines.append(f"    {stmt_str}")
            else:
                lines.append("    (no statements recorded)")

            if block.linear_events:
                lines.append(f"    Linear events: {len(block.linear_events)}")
                for event in block.linear_events:
                    lines.append(f"      {event}")

            if block.pcir:
                lines.append(f"    PCIR: {len(block.pcir)} instructions")

        lines.append("\nEdges:")
        for edge in self._cfg.edges:
            lines.append(f"  B{edge.source_id} -> B{edge.target_id} [{edge.kind}]")

        lines.append("=== End CFG ===\n")

        msg = "\n".join(lines)
        if use_print:
            print(msg)
        elif level == 0:
            logger.debug(msg)
        else:
            logger.info(msg)
