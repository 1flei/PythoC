"""
Per-block Captured IR (PCIR) - Virtual registers and deferred instructions.

During the AST visitor walk, ALL builder calls are recorded as PCIR instructions
(not emitted). After the CFG is fully built, a replay phase emits the actual
backend instructions by walking the PCIR instructions in each block.

Key classes:
- VReg: Virtual register representing a not-yet-emitted backend value
- PCIRInst: A single recorded builder call
"""

from __future__ import annotations
import ast
from dataclasses import dataclass, field
from typing import Optional, Any, Tuple, List
from ..valueref import ensure_ir, get_type, wrap_value


def merge_values(builder, incoming, pc_type, *, as_place=False):
    """Merge incoming values or places and retain their PC type."""
    first, _ = incoming[0]
    if len(incoming) == 1:
        merged = ensure_ir(first)
    else:
        merged = builder.phi(get_type(first))
        for value, predecessor in incoming:
            merged.add_incoming(ensure_ir(value), predecessor)
    if as_place:
        return wrap_value(merged, kind="address", type_hint=pc_type, address=merged)
    return wrap_value(merged, kind="value", type_hint=pc_type)


class VReg:
    """Virtual register representing a not-yet-emitted backend value.

    VRegs carry type information so the visitor's type-dependent logic
    (coercion, signed vs unsigned, etc.) still works during the build phase
    before replay. The Builder provides the register's type.
    """
    __slots__ = ('id', 'type', '_resolved')

    def __init__(self, value_type: Any, id: int):
        self.id = id
        self.type = value_type
        self._resolved = None  # Backend value (set during replay)

    def resolve(self) -> Any:
        """Get the resolved backend value (only valid after replay)."""
        assert self._resolved is not None, f"VReg {self.id} not yet resolved"
        return self._resolved

    def set_resolved(self, value: Any):
        """Set the resolved backend value during replay."""
        self._resolved = value

    @property
    def is_resolved(self) -> bool:
        return self._resolved is not None

    @property
    def name(self) -> str:
        """Synthetic name based on VReg ID."""
        return f"vreg.{self.id}"

    def get_reference(self) -> str:
        """Return a reference string."""
        return f"%vreg.{self.id}"

    def __repr__(self):
        return f"VReg({self.id}, {self.type})"


class SentinelBlock:
    """Placeholder for a backend block during the PCIR recording phase.

    Stores the CFG block ID and will be mapped to a backend block during replay.
    Also carries attributes that existing code might check (name, is_terminated).
    """
    __slots__ = ('_cfg_block_id', 'name', '_is_terminated')

    def __init__(self, cfg_block_id: int, name: str = ""):
        self._cfg_block_id = cfg_block_id
        self.name = name
        self._is_terminated = False

    @property
    def is_terminated(self) -> bool:
        return self._is_terminated

    def __repr__(self):
        return f"SentinelBlock(cfg={self._cfg_block_id}, name={self.name})"


class VRegPhi:
    """Virtual PHI node that supports add_incoming during PCIR recording.

    Unlike regular VReg, a VRegPhi records incoming edges and replays them.
    """
    __slots__ = ('id', 'type', '_resolved', '_incomings')

    def __init__(self, value_type: Any, id: int):
        self.id = id
        self.type = value_type
        self._resolved = None
        self._incomings: List[Tuple[Any, Any]] = []  # (value, block) pairs

    def resolve(self) -> Any:
        assert self._resolved is not None, f"VRegPhi {self.id} not yet resolved"
        return self._resolved

    def set_resolved(self, value: Any):
        self._resolved = value

    @property
    def is_resolved(self) -> bool:
        return self._resolved is not None

    @property
    def name(self) -> str:
        return f"vreg.phi.{self.id}"

    def get_reference(self) -> str:
        return f"%vreg.phi.{self.id}"

    def add_incoming(self, value: Any, block: Any):
        """Record an incoming edge (value, block) for later replay."""
        self._incomings.append((value, block))

    def __repr__(self):
        return f"VRegPhi({self.id}, {self.type}, incomings={len(self._incomings)})"


class VRegSwitch:
    """Virtual switch instruction that supports add_case during PCIR recording."""
    __slots__ = ('id', '_resolved', '_cases', '_parent_sentinel')

    def __init__(self, parent_sentinel: SentinelBlock, id: int):
        self.id = id
        self._resolved = None  # Backend switch
        self._cases: List[Tuple[Any, Any]] = []  # (value, block) pairs
        self._parent_sentinel = parent_sentinel

    def resolve(self) -> Any:
        assert self._resolved is not None, f"VRegSwitch {self.id} not yet resolved"
        return self._resolved

    def set_resolved(self, value: Any):
        self._resolved = value

    @property
    def is_resolved(self) -> bool:
        return self._resolved is not None

    @property
    def parent(self):
        """Return the sentinel block."""
        return self._parent_sentinel

    def add_case(self, value: Any, block: Any):
        """Record a case for later replay."""
        self._cases.append((value, block))

    def __repr__(self):
        return f"VRegSwitch({self.id}, cases={len(self._cases)})"


@dataclass
class PCIRInst:
    """A single recorded builder call.

    Attributes:
        op: Builder method name ('add', 'store', 'branch', etc.)
        args: Positional args (may contain VRegs and backend operands)
        kwargs: Keyword args
        result: Output VReg (None for void ops: store, branch, ret, etc.)
        node: Optional AST node used for debug location.
    """
    op: str
    args: tuple
    kwargs: dict = field(default_factory=dict)
    result: Any = None  # VReg, VRegPhi, VRegSwitch, or None
    node: Optional[ast.AST] = None

    def __repr__(self):
        result_str = f" -> {self.result}" if self.result is not None else ""
        return f"PCIRInst({self.op}({len(self.args)} args){result_str})"


def aggregate_storage_values(blocks, can_keep_in_storage, *, indirect_return):
    """Keep backend-selected results only when all uses accept storage."""
    eligible = {
        inst.result for block in blocks for inst in block.pcir
        if isinstance(inst.result, VReg) and can_keep_in_storage(inst)
    }
    if not eligible:
        return eligible

    def discard_uses(operands):
        for operand in operands:
            if isinstance(operand, VReg):
                eligible.discard(operand)
            elif isinstance(operand, (tuple, list)):
                discard_uses(operand)

    for block in blocks:
        for inst in block.pcir:
            operands = inst.args
            if inst.op in ('store', 'store_volatile'):
                operands = operands[1:]
            elif inst.op == 'ret' and indirect_return:
                operands = ()
            elif (inst.op == 'call' and inst.kwargs.get('arg_type_hints')
                  and inst.kwargs.get('native_abi') is None):
                typed = len(inst.kwargs['arg_type_hints'])
                operands = (operands[0], *operands[1][typed:], *operands[2:])
            discard_uses(operands)
            discard_uses(inst.kwargs.values())
            if isinstance(inst.result, VRegPhi):
                discard_uses(inst.result._incomings)
    return eligible


def resolve_arg(arg: Any, block_map: dict) -> Any:
    """Resolve a single PCIR argument for backend replay.

    Handles:
    - VReg/VRegPhi/VRegSwitch -> resolved backend value
    - SentinelBlock -> backend block from block_map
    - Backend operands and Python primitives -> as-is
    - list/tuple of args -> recursively resolve
    """
    if isinstance(arg, (VReg, VRegPhi)):
        return arg.resolve()
    if isinstance(arg, VRegSwitch):
        return arg.resolve()
    if isinstance(arg, SentinelBlock):
        real_block = block_map.get(arg._cfg_block_id)
        if real_block is None:
            raise ValueError(f"SentinelBlock {arg._cfg_block_id} not found in block_map")
        return real_block
    if isinstance(arg, (list, tuple)):
        resolved = [resolve_arg(a, block_map) for a in arg]
        return type(arg)(resolved)
    return arg
