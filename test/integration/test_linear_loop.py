"""
Tests for linear token handling in loop statements

Key rules for linear tokens in loops:
1. Loop body is treated as a branch - linear state at end must match state at start
2. Token created inside loop: must be consumed within same iteration
3. Token reassigned in loop: allowed if state is consistent (consume + create new)
4. for-else: else branch runs when loop completes normally (no break)
5. External token consumed without reassignment: ERROR (state changes across iterations)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

import unittest
from contextlib import redirect_stderr
from io import StringIO

from pythoc.decorators.compile import compile
from pythoc.builtin_entities import linear, consume, void, i32, i8, struct
from pythoc import move
from pythoc.logger import set_raise_on_error

# Enable exception raising for tests that expect to catch exceptions
set_raise_on_error(True)
from pythoc.build.output_manager import clear_failed_group
from pythoc.build import flush_all_pending_outputs
from pythoc import seq, assume, refined
from pythoc.libc.stdio import printf


# =============================================================================
# Helper types and functions for linear reassignment tests
# =============================================================================

TestProof = refined[linear, "TestProof"]


@compile
def make_value() -> struct[TestProof, i32]:
    """Create a test value with proof"""
    prf: TestProof = assume(linear(), "TestProof")
    return prf, 42


@compile
def transform(prf: TestProof, val: i32) -> struct[TestProof, i32]:
    """Transform value, consuming and producing proof"""
    consume(prf)
    new_prf: TestProof = assume(linear(), "TestProof")
    return new_prf, val + 1


# =============================================================================
# Valid patterns - Loop with linear tokens
# =============================================================================

@compile
def test_token_before_loop_consume_after(n: i32) -> void:
    """Token created before loop, consumed after loop"""
    t = linear()
    sum: i32 = 0
    for i in seq(n):
        sum = sum + i
    consume(t)


@compile
def test_token_created_consumed_each_iteration(n: i32) -> i32:
    """Token created and consumed within each iteration"""
    sum: i32 = 0
    for i in seq(n):
        t = linear()
        sum = sum + i
        consume(t)
    return sum


@compile
def test_while_token_before_after(n: i32) -> void:
    """While loop: token before, consume after"""
    t = linear()
    i: i32 = 0
    while i < n:
        i = i + 1
    consume(t)


@compile
def test_while_token_each_iteration(n: i32) -> i32:
    """While loop: token created and consumed each iteration"""
    sum: i32 = 0
    i: i32 = 0
    while i < n:
        t = linear()
        sum = sum + i
        consume(t)
        i = i + 1
    return sum


@compile
def test_for_else_token_in_else(n: i32) -> void:
    """Token consumed in else branch (loop completes normally)"""
    t = linear()
    for i in seq(n):
        pass
    else:
        consume(t)


@compile
def test_for_else_no_break_consume_else(n: i32) -> i32:
    """For-else: no break, else executes and consumes"""
    t = linear()
    sum: i32 = 0
    for i in seq(n):
        sum = sum + i
    else:
        consume(t)
        sum = sum + 100
    return sum


@compile
def test_nested_loop_token_outer(a: i32, b: i32) -> void:
    """Nested loops: token created before, consumed after all"""
    t = linear()
    sum: i32 = 0
    for i in seq(a):
        for j in seq(b):
            sum = sum + i * j
    consume(t)


@compile
def test_nested_loop_token_each_inner(a: i32, b: i32) -> i32:
    """Nested loops: token created and consumed in inner loop"""
    sum: i32 = 0
    for i in seq(a):
        for j in seq(b):
            t = linear()
            sum = sum + i + j
            consume(t)
    return sum


@compile
def test_constant_for_token_before_after() -> void:
    """Constant for loop: token before, consume after"""
    t = linear()
    sum: i32 = 0
    for i in [1, 2, 3, 4, 5]:
        sum = sum + i
    consume(t)


@compile
def test_constant_for_token_each_iteration() -> i32:
    """Constant for loop: token each iteration"""
    sum: i32 = 0
    for i in [10, 20, 30]:
        t = linear()
        sum = sum + i
        consume(t)
    return sum

@compile
def test_consume_early_break() -> i32:
    """Test consume early break"""
    while True:
        t = linear()
        consume(t)
        break
        consume(t)
    return 0


@compile
def consume_linear_void(t: linear) -> void:
    """Helper: consume token"""
    consume(t)


@compile
def test_loop_pass_token_to_function(n: i32) -> void:
    """Pass token to function after loop"""
    t = linear()
    sum: i32 = 0
    for i in seq(n):
        sum = sum + i
    consume_linear_void(move(t))


@compile
def test_multiple_tokens_loop(n: i32) -> void:
    """Multiple tokens: both consumed after loop"""
    t1 = linear()
    t2 = linear()
    for i in seq(n):
        pass
    consume(t1)
    consume(t2)


@compile
def test_while_break(n: i32) -> void:
    """Test while break"""
    t1 = linear()
    t2 = linear()
    while True:
        consume(t1)
        consume(t2)
        break


@compile
def test_while_reassign(n: i32) -> void:
    """Test while break"""
    t1 = linear()
    while True:
        consume(t1)
        t1 = linear()
        if n > 0:
            consume(t1)
            break


@compile
def test_while_if(n: i32) -> void:
    """Test while break with if false"""
    t1 = linear()
    t2 = linear()
    while True:
        if False:
            consume(t1)
            break
    consume(t1)
    consume(t2)


@compile
def test_while_never_end(n: i32) -> void:
    """Test while break with if false"""
    t1 = linear()
    t2 = linear()
    while True:
        pass
    consume(t1)
    consume(t2)


@compile
def test_while_pred(n: i32, pred: i32) -> void:
    """Test while break with pred"""
    t1 = linear()
    t2 = linear()
    while True:
        if pred > 0:
            consume(t1)
            consume(t2)
            break
    return


@compile
def test_while_pred2(n: i32, pred: i32) -> linear:
    """Test while break with pred"""
    t1 = linear()
    t2 = linear()
    while True:
        if pred > 100:
            break
        if pred > 0:
            consume(t1)
            return t2
    consume(t2)
    return t1


# =============================================================================
# Error cases - these should fail to compile
# =============================================================================

def test_for_consume_in_body_error():
    """Test error when consuming token in loop body"""
    source_file = os.path.abspath(__file__)
    group_key = (source_file, 'module', 'bad_for_consume')
    try:
        @compile(suffix="bad_for_consume")
        def bad_for_consume(n: i32) -> void:
            t = linear()
            for i in seq(n):
                consume(t)  # ERROR: would consume multiple times

        flush_all_pending_outputs()
        return False, "should have raised RuntimeError"
    except RuntimeError as e:
        return True, str(e)
    finally:
        clear_failed_group(group_key)


def test_while_consume_in_body_error():
    """Test error when consuming token in while body"""
    source_file = os.path.abspath(__file__)
    group_key = (source_file, 'module', 'bad_while_consume')
    try:
        @compile(suffix="bad_while_consume")
        def bad_while_consume(n: i32) -> void:
            t = linear()
            i: i32 = 0
            while i < n:
                consume(t)  # ERROR: would consume multiple times
                i = i + 1

        flush_all_pending_outputs()
        return False, "should have raised RuntimeError"
    except RuntimeError as e:
        return True, str(e)
    finally:
        clear_failed_group(group_key)


def test_for_token_not_consumed_error():
    """Test error when token created in loop but not consumed"""
    source_file = os.path.abspath(__file__)
    group_key = (source_file, 'module', 'bad_for_no_consume')
    try:
        @compile(suffix="bad_for_no_consume")
        def bad_for_no_consume(n: i32) -> void:
            for i in seq(n):
                t = linear()
                # ERROR: t not consumed in this iteration

        flush_all_pending_outputs()
        return False, "should have raised RuntimeError"
    except RuntimeError as e:
        return True, str(e)
    finally:
        clear_failed_group(group_key)


def test_for_else_inconsistent_error():
    """Test error when for-else branches handle token inconsistently
    
    This tests the case where a token is consumed in the loop body
    WITHOUT a break, causing state inconsistency across iterations.
    """
    source_file = os.path.abspath(__file__)
    group_key = (source_file, 'module', 'bad_for_else')
    try:
        @compile(suffix="bad_for_else")
        def bad_for_else(n: i32) -> void:
            t = linear()
            for i in seq(n):
                if i == 5:
                    consume(t)  # ERROR: consumed without break, next iteration sees consumed state
            else:
                consume(t)

        flush_all_pending_outputs()
        return False, "should have raised RuntimeError"
    except RuntimeError as e:
        return True, str(e)
    finally:
        clear_failed_group(group_key)


def test_nested_loop_outer_consume_inner_error():
    """Test error when outer token consumed in inner loop"""
    source_file = os.path.abspath(__file__)
    group_key = (source_file, 'module', 'bad_nested_consume')
    try:
        @compile(suffix="bad_nested_consume")
        def bad_nested_consume(a: i32, b: i32) -> void:
            t = linear()
            for i in seq(a):
                for j in seq(b):
                    consume(t)  # ERROR: would consume multiple times

        flush_all_pending_outputs()
        return False, "should have raised RuntimeError"
    except RuntimeError as e:
        return True, str(e)
    finally:
        clear_failed_group(group_key)


def test_token_after_loop_not_consumed_error():
    """Test error when token not consumed after loop"""
    source_file = os.path.abspath(__file__)
    group_key = (source_file, 'module', 'bad_no_consume_after')
    try:
        @compile(suffix="bad_no_consume_after")
        def bad_no_consume_after(n: i32) -> void:
            t = linear()
            for i in seq(n):
                pass
            # ERROR: t not consumed

        flush_all_pending_outputs()
        return False, "should have raised RuntimeError"
    except RuntimeError as e:
        err_str = str(e).lower()
        # Accept various error messages related to linear token issues
        if ("not consumed" in err_str or
            "linear tokens not consumed" in err_str or
            "inconsistent linear states" in err_str or
            "loop body changes linear state" in err_str):
            return True, str(e)
        return False, f"wrong error: {e}"
    finally:
        clear_failed_group(group_key)


# =============================================================================
# Test runner
# =============================================================================

class TestLinearLoop(unittest.TestCase):
    """Test linear token handling in loop statements"""

    def test_valid_token_before_after(self):
        """Test token before loop, consume after"""
        test_token_before_loop_consume_after(5)
        test_token_before_loop_consume_after(0)

    def test_valid_token_each_iteration(self):
        """Test token created and consumed each iteration"""
        result = test_token_created_consumed_each_iteration(5)
        self.assertEqual(result, 10)  # 0+1+2+3+4

    def test_valid_while_before_after(self):
        """Test while loop with token before/after"""
        test_while_token_before_after(5)
        test_while_token_before_after(0)

    def test_valid_while_each_iteration(self):
        """Test while loop with token each iteration"""
        result = test_while_token_each_iteration(5)
        self.assertEqual(result, 10)  # 0+1+2+3+4

    def test_valid_for_else_consume_else(self):
        """Test for-else with consume in else"""
        test_for_else_token_in_else(5)
        test_for_else_token_in_else(0)

    def test_valid_for_else_no_break(self):
        """Test for-else no break pattern"""
        result = test_for_else_no_break_consume_else(5)
        self.assertEqual(result, 110)  # 0+1+2+3+4+100

    def test_valid_nested_loop_outer(self):
        """Test nested loops with outer token"""
        test_nested_loop_token_outer(3, 3)
        test_nested_loop_token_outer(0, 5)

    def test_valid_nested_loop_inner(self):
        """Test nested loops with inner token"""
        result = test_nested_loop_token_each_inner(3, 2)
        # i=0: j=0,1 -> 0+1=1; i=1: j=0,1 -> 1+2=3; i=2: j=0,1 -> 2+3=5
        self.assertEqual(result, 9)

    def test_valid_constant_for_before_after(self):
        """Test constant for loop with token before/after"""
        test_constant_for_token_before_after()

    def test_valid_constant_for_each(self):
        """Test constant for loop with token each iteration"""
        result = test_constant_for_token_each_iteration()
        self.assertEqual(result, 60)  # 10+20+30

    def test_valid_pass_to_function(self):
        """Test passing token to function after loop"""
        test_loop_pass_token_to_function(5)

    def test_valid_multiple_tokens(self):
        """Test multiple tokens with loop"""
        test_multiple_tokens_loop(5)

    def test_valid_consume_early_break(self):
        """Token consumed before break; code after break is unreachable"""
        result = test_consume_early_break()
        self.assertEqual(result, 0)

    def test_valid_while_break(self):
        """Both tokens consumed before unconditional break"""
        test_while_break(0)
        test_while_break(5)

    def test_valid_while_reassign(self):
        """Token consumed and recreated each iteration; break consumes it

        Note: n <= 0 loops forever by construction, so only n > 0 is called.
        """
        test_while_reassign(1)
        test_while_reassign(5)

    def test_valid_while_if_compile_only(self):
        """while True with dead break (if False) must still compile

        The loop never exits at runtime (the break is dead code), so this
        is compile-only: the function is part of the default compile group
        and flushing must not raise. Calling it would hang forever.
        """
        flush_all_pending_outputs()

    def test_valid_while_never_end_compile_only(self):
        """while True: pass with consumes after the loop must still compile

        Same rationale as test_valid_while_if_compile_only: infinite loop,
        verified for compilation only.
        """
        flush_all_pending_outputs()

    def test_valid_while_pred(self):
        """Tokens consumed on the pred-guarded break path (pred > 0)

        Note: pred <= 0 loops forever by construction, so only pred > 0.
        """
        test_while_pred(0, 1)
        test_while_pred(0, 5)

    def test_valid_while_pred2(self):
        """Break path returns t1, early-return path returns t2

        A linear return value crosses the Python boundary as None; both
        ownership paths must compile and run.
        """
        # pred > 100: break, consume(t2), return t1
        self.assertIsNone(test_while_pred2(0, 200))
        # 0 < pred <= 100: consume(t1), return t2
        self.assertIsNone(test_while_pred2(0, 5))

    def test_error_for_consume_in_body(self):
        """Test error: consume in for body"""
        output = StringIO()
        with redirect_stderr(output):
            passed, msg = test_for_consume_in_body_error()
        self.assertTrue(passed, msg)
        loop_line = test_for_consume_in_body_error.__code__.co_firstlineno + 8
        self.assertIn(f'[test_linear_loop.py:{loop_line}:13]', output.getvalue())
        self.assertIn('t: held at loop entry, unavailable at the end', msg)

    def test_error_while_consume_in_body(self):
        """Test error: consume in while body"""
        passed, msg = test_while_consume_in_body_error()
        self.assertTrue(passed, msg)

    def test_error_for_token_not_consumed(self):
        """Test error: token in loop not consumed"""
        passed, msg = test_for_token_not_consumed_error()
        self.assertTrue(passed, msg)

    def test_error_for_else_inconsistent(self):
        """Test error: for-else inconsistent"""
        passed, msg = test_for_else_inconsistent_error()
        self.assertTrue(passed, msg)

    def test_error_nested_outer_in_inner(self):
        """Test error: outer token consumed in inner loop"""
        passed, msg = test_nested_loop_outer_consume_inner_error()
        self.assertTrue(passed, msg)

    def test_error_not_consumed_after_loop(self):
        """Test error: token not consumed after loop"""
        passed, msg = test_token_after_loop_not_consumed_error()
        self.assertTrue(passed, msg)


# =============================================================================
# Linear reassignment in loop tests (merged from test_linear_in_loop.py)
# =============================================================================

@compile
def test_linear_inside_while_loop(iterations: i32) -> i32:
    """Linear token created and consumed inside while loop body"""
    result: i32 = 0
    i: i32 = 0
    while i < iterations:
        prf, val = make_value()
        result = result + val
        consume(prf)
        i = i + 1
    return result


@compile
def test_linear_reassign_in_while_loop(iterations: i32) -> i32:
    """Linear token reassigned in each while iteration - key feature!"""
    prf, val = make_value()
    
    i: i32 = 0
    while i < iterations:
        prf, val = transform(prf, val)
        i = i + 1
    
    consume(prf)
    return val


@compile
def test_linear_unrolled_workaround(iterations: i32) -> i32:
    """Workaround: manually unroll the loop (no longer needed!)"""
    prf, val = make_value()
    
    if iterations >= 1:
        prf, val = transform(prf, val)
    if iterations >= 2:
        prf, val = transform(prf, val)
    if iterations >= 3:
        prf, val = transform(prf, val)
    if iterations >= 4:
        prf, val = transform(prf, val)
    if iterations >= 5:
        prf, val = transform(prf, val)
    
    consume(prf)
    return val


@compile
def test_multiple_linear_reassign_in_loop(iterations: i32) -> i32:
    """Multiple linear tokens reassigned in loop"""
    prf1, val1 = make_value()
    prf2, val2 = make_value()
    
    i: i32 = 0
    while i < iterations:
        prf1, val1 = transform(prf1, val1)
        prf2, val2 = transform(prf2, val2)
        i = i + 1
    
    consume(prf1)
    consume(prf2)
    return val1 + val2


class TestLinearReassignInLoop(unittest.TestCase):
    """Test linear token reassignment in loops"""

    def test_linear_inside_while(self):
        """Test linear created and consumed inside while"""
        result = test_linear_inside_while_loop(3)
        self.assertEqual(result, 126)  # 42 * 3

    def test_linear_reassign_in_while(self):
        """Test linear reassigned in while - key feature"""
        result = test_linear_reassign_in_while_loop(5)
        self.assertEqual(result, 47)  # 42 + 5

    def test_linear_unrolled(self):
        """Test unrolled workaround still works"""
        result = test_linear_unrolled_workaround(3)
        self.assertEqual(result, 45)  # 42 + 3

    def test_multiple_linear_reassign(self):
        """Test multiple linear tokens reassigned in loop"""
        result = test_multiple_linear_reassign_in_loop(3)
        self.assertEqual(result, 90)  # (42+3) + (42+3)


if __name__ == "__main__":
    unittest.main()
