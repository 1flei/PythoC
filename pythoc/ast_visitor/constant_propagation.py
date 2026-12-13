"""Propagate constants along executable PCIR edges before backend replay."""

from collections import defaultdict
from collections.abc import Hashable
from dataclasses import dataclass, field
from heapq import heappop, heappush

from .pcir import VReg, VRegPhi


_PENDING = object()
_VARYING = None
_REGISTERS = (VReg, VRegPhi)


@dataclass(frozen=True)
class _Constant:
    key: Hashable
    value: object = field(compare=False)


def _meet(left, right):
    if left is _PENDING:
        return right
    if right is _PENDING or left == right:
        return left
    return _VARYING


def _registers(operand):
    if isinstance(operand, _REGISTERS):
        yield operand
    elif isinstance(operand, (list, tuple)):
        for item in operand:
            yield from _registers(item)
    elif isinstance(operand, dict):
        for item in operand.values():
            yield from _registers(item)


def _instruction_uses(instruction, args):
    yield from _registers(args)
    yield from _registers(instruction.kwargs)
    if isinstance(instruction.result, VRegPhi):
        yield from _registers(instruction.result._incomings)


def _memory_accesses(builder, blocks, entry_id, known_indices):
    """Identify fixed projections of private entry allocations."""
    aliases = {}
    storage_types = {}
    escaped = set()
    addresses = set()
    loads = set()
    unresolved_indices = set()
    users = defaultdict(set)
    for block in blocks:
        for inst in block.pcir:
            args = inst.args
            for reg in _instruction_uses(inst, args):
                users[reg].add(block.id)
            if (inst.op == 'alloca' and block.id == entry_id
                    and len(args) == 1 and inst.kwargs.get('size') is None):
                root = inst.result
                aliases[root] = (root, ())
                storage_types[root] = args[0]
            elif inst.op == 'gep' and isinstance(args[0], VReg) and args[0] in aliases:
                root, path = aliases[args[0]]
                indices = [known_indices.get(index, index) if isinstance(index, _REGISTERS)
                           else index for index in args[1]]
                projection = builder.project_storage(storage_types[root], path, indices)
                if projection is None:
                    unresolved_indices.update(_registers(indices))
                else:
                    aliases[inst.result] = (root, projection)
                    args = args[1:]
            elif inst.op == 'load':
                if isinstance(args[0], VReg):
                    loads.add(args[0])
                args = args[1:]
            elif inst.op == 'store':
                if isinstance(args[1], VReg):
                    addresses.add(args[1])
                args = (args[0], *args[2:])
            for reg in _instruction_uses(inst, args):
                if reg in aliases:
                    escaped.add(aliases[reg][0])

    paths = defaultdict(set)
    for reg in loads & aliases.keys():
        root, path = aliases[reg]
        if root not in escaped:
            paths[root].add(path)
    places = {reg: aliases[reg] for reg in (loads | addresses) & aliases.keys()
              if aliases[reg][0] in paths}
    return users, places, paths, unresolved_indices


class _Propagation:
    def __init__(self, builder, cfg, blocks, known_indices):
        self.builder = builder
        self.cfg = cfg
        self.blocks = {block.id: block for block in blocks}
        self.order = {block.id: index for index, block in enumerate(blocks)}
        self.successors = {block.id: {edge.target_id for edge in cfg.get_successors(block.id)}
                           for block in blocks}
        self.edges = defaultdict(set)
        self.incoming = defaultdict(set)
        self.values = {}
        self.output = {}
        self.queue = []
        self.queued = set()
        self.users, self.places, self.paths, self.unresolved_indices = _memory_accesses(
            builder, blocks, cfg.entry_id, known_indices,
        )

    def _queue(self, block):
        if block != self.cfg.exit_id and block not in self.queued:
            heappush(self.queue, (self.order[block], block))
            self.queued.add(block)

    def _fact(self, value):
        if isinstance(value, _REGISTERS):
            return self.values.get(value, _PENDING)
        key = self.builder.constant_key(value)
        return _VARYING if key is None else _Constant(key, value)

    def _replace_known(self, operand):
        if isinstance(operand, _REGISTERS):
            fact = self._fact(operand)
            return fact.value if isinstance(fact, _Constant) else operand
        if isinstance(operand, (tuple, list)):
            return type(operand)(self._replace_known(item) for item in operand)
        return operand

    def _publish(self, result, fact):
        previous = self.values.get(result, _PENDING)
        merged = _meet(previous, fact)
        if merged != previous:
            self.values[result] = merged
            for block in self.users[result]:
                if block == self.cfg.entry_id or self.incoming[block]:
                    self._queue(block)

    def _join_memory(self, block):
        if block == self.cfg.entry_id:
            return {}
        predecessors = iter(self.incoming[block])
        memory = dict(self.output[next(predecessors)])
        for predecessor in predecessors:
            previous = self.output[predecessor]
            memory = {place: _meet(fact, previous[place])
                      for place, fact in memory.items() if place in previous}
        return {place: fact for place, fact in memory.items() if fact is not _VARYING}

    def _phi(self, phi, block):
        value = _PENDING
        for operand, predecessor in phi._incomings:
            if predecessor._cfg_block_id in self.incoming[block]:
                value = _meet(value, self._fact(operand))
        return value

    def _evaluate(self, inst):
        if not self.builder.can_fold_constant(inst.op, inst.args):
            return _VARYING
        args = self._replace_known(inst.args)
        folded = self.builder.fold_constant(inst.op, args, inst.kwargs)
        if folded is not None:
            return self._fact(folded)
        if any(self._fact(reg) is _PENDING for reg in _registers(args)):
            return _PENDING
        return _VARYING

    def _constant_target(self, terminal, fact):
        if not isinstance(fact, _Constant):
            return None
        if terminal.op == 'cbranch':
            decision = self.builder.constant_condition(fact.value)
            return None if decision is None else terminal.args[1 if decision else 2]
        all_known = True
        for value, target in terminal.result._cases:
            key = self.builder.constant_key(value)
            if key == fact.key:
                return target
            all_known &= key is not None
        return terminal.args[1] if all_known else None

    def _targets(self, block, terminal):
        if terminal is not None and terminal.op in ('cbranch', 'switch'):
            fact = self._fact(terminal.args[0])
            if fact is _PENDING:
                return ()
            target = self._constant_target(terminal, fact)
            if target is not None:
                return (target._cfg_block_id,)
        return self.successors[block]

    def _store(self, memory, place, fact):
        root, path = place
        for other in self.paths[root]:
            target = root, other
            if other == path:
                updated = fact
            elif other[:len(path)] == path:
                updated = fact
                if isinstance(fact, _Constant):
                    updated = self._fact(self.builder.fold_constant(
                        'extract_value', (fact.value, other[len(path):]), {},
                    ))
            elif path[:len(other)] == other:
                previous = memory.get(target, _VARYING)
                if previous is _VARYING or fact is _VARYING:
                    updated = _VARYING
                elif previous is _PENDING or fact is _PENDING:
                    updated = _PENDING
                else:
                    updated = self._fact(self.builder.fold_constant(
                        'insert_value', (previous.value, fact.value, path[len(other):]), {},
                    ))
            else:
                continue

            if updated is _VARYING:
                memory.pop(target, None)
            else:
                memory[target] = updated

    def _place(self, operand):
        return self.places.get(operand) if isinstance(operand, VReg) else None

    def _visit(self, block):
        memory = self._join_memory(block)
        instructions = self.blocks[block].pcir
        for inst in instructions:
            result = inst.result
            if inst.op == 'store':
                value, address = inst.args[:2]
                place = self._place(address)
                if place is not None:
                    self._store(memory, place, self._fact(value))
            elif isinstance(result, _REGISTERS):
                if isinstance(result, VRegPhi):
                    fact = self._phi(result, block)
                elif inst.op == 'load' and (place := self._place(inst.args[0])) is not None:
                    fact = memory.get(place, _VARYING)
                else:
                    fact = self._evaluate(inst)
                self._publish(result, fact)

        changed = memory != self.output.get(block)
        self.output[block] = memory
        terminal = instructions[-1] if instructions else None
        for target in self._targets(block, terminal):
            if target not in self.edges[block]:
                self.edges[block].add(target)
                self.incoming[target].add(block)
                self._queue(target)
        if changed:
            for target in self.edges[block]:
                self._queue(target)

    def run(self):
        self._queue(self.cfg.entry_id)
        while self.queue:
            _, block = heappop(self.queue)
            self.queued.remove(block)
            self._visit(block)
        return {result: fact.value for result, fact in self.values.items()
                if isinstance(fact, _Constant)}


def propagate_constants(builder, cfg, blocks):
    known_indices = {}
    while True:
        analysis = _Propagation(builder, cfg, blocks, known_indices)
        constants = analysis.run()
        discovered = {index: constants[index] for index in analysis.unresolved_indices
                      if index in constants}
        if not discovered:
            return constants
        # A proof obtained without tracking this allocation can make its
        # projections private in the next analysis.
        known_indices.update(discovered)


def constant_region_values(builder, cfg, continuation):
    """Read an isolated expression with no effects on its executable paths."""
    entry = cfg.blocks[cfg.entry_id]
    if continuation == cfg.entry_id and not entry.pcir and not entry.linear_events:
        return {}

    analysis = _Propagation(builder, cfg, cfg.topological_order(), {})
    constants = analysis.run()
    if continuation not in analysis.output:
        return None
    for block in analysis.output:
        instructions = cfg.blocks[block]
        if instructions.linear_events:
            return None
        for inst in instructions.pcir:
            if inst.op == 'branch' or inst.result in constants:
                continue
            if (inst.op in ('cbranch', 'switch')
                    and analysis._constant_target(inst, analysis._fact(inst.args[0])) is not None):
                continue
            return None
    return constants
