"""Typed constant evaluation and propagation through actual compiled functions."""

from pathlib import Path
import unittest

from llvmlite import binding

from pythoc import (
    array, bool as pc_bool, compile, f64, i32, i64, ptr, simd, sizeof, static, struct, typeof, volatile,
)
from pythoc.build.output_manager import get_output_manager
from pythoc.build import flush_all_pending_outputs
from pythoc.config import config
from pythoc.native_executor import get_multi_so_executor
from pythoc.session import CompileSession
from test.utils.test_utils import DeferredTestCase


class ConstantPropagationTest(DeferredTestCase):
    def setUp(self):
        for context in (CompileSession(), config.override(opt_level=0, save_unopt_ir=True)):
            context.__enter__()
            self.addCleanup(context.__exit__, None, None, None)

    def execute(self, function, *arguments):
        return get_multi_so_executor().execute_function(function)(*arguments)

    def return_operands(self, function):
        group = get_output_manager().get_group(function._group_key)
        path = Path(group['ir_file']).with_suffix('.unopt.ll')
        with binding.parse_assembly(path.read_text()) as module:
            fn = module.get_function(function._actual_func_name)
            return [operand.get_constant_value() if operand.is_constant else None
                    for block in fn.blocks for inst in block.instructions if inst.opcode == 'ret'
                    for operand in inst.operands]

    def test_typed_static_initializers_use_the_same_constant_operations(self):
        @compile
        class Seeds:
            array_values: static[array[i32, 3]] = lambda: (
                (i32(3) << i32(3)) | i32(1),
                i32(i64(-19) / i64(4)),
                i32(f64(-5.5) % f64(2) + f64(9)),
            )
            selected: static[i32] = lambda: i32(42) if i64(4) > i64(3) else i32(99)
            short_circuit: static[i32] = lambda: i32(i32(2) > i32(1) and i32(0) < i32(4))

        @compile(suffix="static_fold")
        def seeds() -> i32:
            holder: struct[i32, i32] = (0, Seeds.selected)
            return (Seeds.array_values[0] + Seeds.array_values[1] + Seeds.array_values[2]
                    + holder[i32(2) >> i32(1)] + Seeds.short_circuit)

        flush_all_pending_outputs()
        self.assertEqual(self.execute(seeds), 71)

    def test_typed_extents_in_annotations_use_constant_values(self):
        words = array[i32, i32(1) << i32(2)]

        @compile(suffix='typed_extents')
        def dimensions(
            carrier: "ptr[i32, None, i32(4) if i32(2) > i32(1) else i32(3)]",
        ) -> i32:
            local: array[i32, i32(2) * i32(2)]
            lane_bytes = sizeof(simd[i32, i32(4) if i32(1) < i32(2) < i32(3) else i32(2)])
            local[3] = carrier[0][0]
            return i32(sizeof(words) + sizeof(typeof(local)) + lane_bytes) + local[3]

        @compile(suffix='typed_extents')
        def run_dimensions() -> i32:
            values: words = (3, 0, 0, 0)
            return dimensions(ptr(values))

        flush_all_pending_outputs()
        self.assertEqual(self.execute(run_dimensions), 51)

    def test_type_extents_cannot_read_a_runtime_local(self):
        @compile(suffix='runtime_extent')
        def invalid(size: i32) -> i32:
            values: array[i32, i32(2) if size > 0 else i32(1)]
            return 0

        with self.assertRaisesRegex(TypeError, 'Type extent requires a compile-time constant'):
            flush_all_pending_outputs()

    def test_link_time_initializer_cannot_read_a_runtime_local(self):
        @compile(suffix='static_requires_link_time_constant')
        def invalid() -> i32:
            local: i32 = 6
            seed: static[i32] = local + i32(1)
            return seed

        with self.assertRaisesRegex(RuntimeError, 'requires a compile-time constant initializer'):
            flush_all_pending_outputs()

    def test_forward_propagation_uses_all_executable_inputs(self):
        @compile(suffix="join")
        def same_value(flag: pc_bool) -> i32:
            value: i32
            if flag:
                value = i32(6) * i32(7)
            else:
                value = i32(44) - i32(2)
            return i32(i64(value) / i64(2))

        @compile(suffix="join")
        def different_values(flag: pc_bool) -> i32:
            value: i32
            if flag:
                value = 5
            else:
                value = 13
            return value + 1

        @compile(suffix="join")
        def executable_inputs() -> i32:
            choice: i32 = 1
            first = i32(6) if choice == 1 else i32(20)
            second: i32
            if first == 6:
                second = 7
            else:
                second = 30
            return first * second

        flush_all_pending_outputs()
        self.assertEqual(self.return_operands(same_value), [21])
        self.assertEqual(self.return_operands(different_values), [None])
        self.assertEqual(self.return_operands(executable_inputs), [42])
        for flag, expected in ((True, 6), (False, 14)):
            self.assertEqual(self.execute(same_value, flag), 21)
            self.assertEqual(self.execute(different_values, flag), expected)
        self.assertEqual(self.execute(executable_inputs), 42)

    def test_back_edges_converge_and_unknown_initializers_do_not_propagate(self):
        @compile(suffix="loops")
        def loop_invariant(count: i32) -> i32:
            value: i32 = 7
            while count > 0:
                value = 7
                count -= 1
            return value * 6

        @compile(suffix="loops")
        def loop_carried(count: i32) -> i32:
            value: i32 = 7
            while count > 0:
                value += 3
                count -= 1
            return value

        @compile(suffix="loops")
        def not_initialized_on_every_path(flag: pc_bool) -> i32:
            value: i32
            if flag:
                value = 7
            return value

        flush_all_pending_outputs()
        self.assertEqual(self.return_operands(loop_invariant), [42])
        self.assertEqual(self.return_operands(loop_carried), [None])
        self.assertEqual(self.return_operands(not_initialized_on_every_path), [None])
        for count, expected in ((0, 7), (5, 22)):
            self.assertEqual(self.execute(loop_carried, count), expected)
            self.assertEqual(self.execute(loop_invariant, count), 42)

    def test_private_aggregate_fields_and_array_elements_propagate(self):
        Row = struct['x': i32, 'y': i32]
        Grid = struct['row': Row, 'data': array[i32, 3]]

        @compile(suffix='projected_reads')
        def nested(flag: pc_bool) -> i32:
            grid: Grid = ((1, 30), (2, 3, 9))
            if flag:
                grid.row.x = 3
            else:
                other: Row = (3, 30)
                grid.row = other
            grid.data[1] = 11
            return grid.row.x + grid.row.y + grid.data[2]

        @compile(suffix='projected_reads')
        def partially_initialized(value: i32) -> i32:
            row: Row
            row.x = 41
            row.y = value
            return row.x + 1

        @compile(suffix='projected_reads')
        def replacement() -> i32:
            row: Row = (5, 6)
            row.x = 40
            other: Row = (19, 23)
            row = other
            return row.x + row.y

        flush_all_pending_outputs()
        for function, arguments in ((nested, (False,)), (nested, (True,)),
                                    (partially_initialized, (5,)), (replacement, ())):
            self.assertEqual(self.return_operands(function), [42])
            self.assertEqual(self.execute(function, *arguments), 42)

    def test_constants_discovered_by_propagation_can_prove_array_projections(self):
        @compile(suffix='proven_indices')
        def indexed() -> i32:
            positions: array[i32, 2] = (0, 1)
            values: array[i32, 2] = (12, 23)
            offset: i32 = 1
            values[positions[offset]] = 30
            return values[0] + values[1]

        flush_all_pending_outputs()
        self.assertEqual(self.return_operands(indexed), [42])
        self.assertEqual(self.execute(indexed), 42)

    def test_dynamic_projections_and_member_escapes_keep_loads(self):
        Row = struct['x': i32, 'y': i32]

        @compile(suffix='projected_aliases')
        def write(address: ptr[i32], value: i32) -> None:
            address[0] = value

        @compile(suffix='projected_aliases')
        def indexed(position: i32) -> i32:
            data: array[i32, 2] = (1, 2)
            data[position] = 40
            return data[0] + data[1]

        @compile(suffix='projected_aliases')
        def escaped(value: i32) -> i32:
            row: Row = (19, 23)
            write(ptr(row.x), value)
            return row.x + row.y

        flush_all_pending_outputs()
        self.assertEqual(self.return_operands(indexed), [None])
        self.assertEqual(self.return_operands(escaped), [None])
        self.assertEqual(self.execute(indexed, 0), 42)
        self.assertEqual(self.execute(indexed, 1), 41)
        self.assertEqual(self.execute(escaped, 7), 30)

    def test_escape_and_observable_storage_are_preserved(self):
        @compile(suffix="effects")
        def replace(slot: ptr[i32], value: i32):
            slot[0] = value

        @compile(suffix="effects")
        def trap_if_called(slot: ptr[i32]) -> i32:
            slot[0] = 42
            return slot[0]

        @compile(suffix="effects")
        def escaped(value: i32) -> i32:
            local: i32 = 0
            replace(ptr(local), value)
            return local

        @compile(suffix="effects")
        def observable() -> i32:
            local: volatile[i32] = 9
            return local

        @compile(suffix="effects")
        def short_circuit() -> i32:
            local: i32 = 6
            choice: i32 = 0
            if choice != 0 and trap_if_called(ptr(local)):
                return -1
            return local

        flush_all_pending_outputs()
        self.assertEqual(self.return_operands(escaped), [None])
        self.assertEqual(self.return_operands(observable), [None])
        self.assertEqual(self.execute(escaped, 42), 42)
        self.assertEqual(self.execute(observable), 9)
        self.assertEqual(self.execute(short_circuit), 6)


if __name__ == '__main__':
    unittest.main()
