"""Exercise capture and replay with opaque, non-LLVM builder values."""

from dataclasses import dataclass
from types import SimpleNamespace
import unittest

from pythoc.ast_visitor.control_flow_builder import ControlFlowBuilder


@dataclass
class _Constant:
    data: object


class _RecordingBackend:
    def __init__(self):
        self.block = 'entry'
        self.replayed = []

    def infer_result_type(self, operation, args, kwargs, *, module=None):
        return {
            'alloca': 'address', 'gep': 'address', 'load': 'word',
            'add': 'word', 'icmp_unsigned': 'condition',
        }.get(operation)

    def can_fold_constant(self, operation, args):
        return operation in ('add', 'icmp_unsigned')

    def fold_constant(self, operation, args, kwargs):
        operands = args[1:] if operation == 'icmp_unsigned' else args
        if self.can_fold_constant(operation, args) and all(
                isinstance(arg, _Constant) for arg in operands):
            left, right = operands
            return _Constant(left.data + right.data if operation == 'add'
                             else left.data == right.data)
        if operation == 'extract_value':
            aggregate, (index,) = args
            return _Constant(aggregate.data[index])
        return None

    def constant_key(self, value):
        if isinstance(value, _Constant):
            return type(value.data), value.data
        return None

    def constant_condition(self, value):
        return value.data if type(value.data) is bool else None

    def project_storage(self, storage_type, path, indices):
        if (storage_type == 'pair' and not path and len(indices) == 2
                and indices[0] == _Constant(0) and indices[1] in (_Constant(0), _Constant(1))):
            return (indices[1].data,)
        return None

    def append_block(self, name, *, reserved=None):
        return name

    def position_at_end(self, block):
        self.block = block

    def prepare_pcir_replay(self, blocks):
        def replay(instruction, args, kwargs):
            self.replayed.append((self.block, instruction.op, args))
            return object()

        return replay

    def finish_unterminated_blocks(self):
        pass


class PCIRConstantPropagationTest(unittest.TestCase):
    def test_pcir_uses_backend_facts_for_projections_and_executable_edges(self):
        backend = _RecordingBackend()
        visitor = SimpleNamespace(module=object(), get_next_label=lambda name: name)
        builder = ControlFlowBuilder(backend, visitor)
        pair = builder.alloca('pair')
        index = builder.alloca('word')
        builder.store(_Constant((7, 15)), pair)
        builder.store(_Constant(1), index)
        builder.store(_Constant(0), _Constant('external address'))

        field = builder.gep(pair, [_Constant(0), builder.load(index)])
        value = builder.load(field)
        increment = builder.add(_Constant(3), _Constant(4))
        self.assertEqual(increment, _Constant(7))
        condition = builder.icmp_unsigned('==', value, _Constant(15))

        yes = builder.create_block('yes')
        no = builder.create_block('no')
        join = builder.create_block('join')
        builder.cbranch(condition, yes, no)
        builder.position_at_end(yes)
        result = builder.add(value, increment)
        builder.branch(join)
        builder.position_at_end(no)
        builder.branch(join)
        builder.position_at_end(join)
        merged = builder.phi('word')
        merged.add_incoming(result, yes)
        merged.add_incoming(_Constant(0), no)
        builder.ret(merged)

        builder.finalize()
        builder.emit_ir()

        self.assertEqual(value.resolve(), _Constant(15))
        self.assertEqual(merged.resolve(), _Constant(22))
        self.assertIn(('join', 'ret', (_Constant(22),)), backend.replayed)
        replayed_ops = {operation for _, operation, _ in backend.replayed}
        self.assertTrue(replayed_ops.isdisjoint({'load', 'add', 'icmp_unsigned', 'phi'}))


if __name__ == '__main__':
    unittest.main()
