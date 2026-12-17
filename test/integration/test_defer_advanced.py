#!/usr/bin/env python3
"""
Advanced tests for defer with inline/closure/yield/linear interactions.

This module tests complex scenarios:
1. Defer in yield functions with break/continue
2. Defer in inline functions with early return
3. Defer with closures
4. Defer with linear types in complex control flow
5. Complex nested scenarios
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

import unittest
from pythoc.decorators.compile import compile
from pythoc.decorators.inline import inline
from pythoc.builtin_entities import void, i32, defer, ptr, label, goto, goto_end, linear, consume
from pythoc.build import flush_all_pending_outputs

from test.utils.test_utils import DeferredTestCase


# =============================================================================
# Helper functions (top-level)
# =============================================================================

@compile(suffix="adv_inc")
def inc(p: ptr[i32]) -> void:
    p[0] = p[0] + 1


@compile(suffix="adv_add")
def add(p: ptr[i32], val: i32) -> void:
    p[0] = p[0] + val


@compile(suffix="adv_consumer")
def consumer(p: ptr[i32], t: linear) -> void:
    consume(t)
    p[0] = p[0] + 1


# =============================================================================
# Top-level generators (yield functions must be at top level)
# =============================================================================

@compile
def gen_with_defer_simple(result_ptr: ptr[i32], n: i32) -> i32:
    """Yield function that registers defer on each yield"""
    i: i32 = 0
    while i < n:
        defer(inc, result_ptr)
        yield i
        i = i + 1


@compile
def gen_internal_defer(result_ptr: ptr[i32], n: i32) -> i32:
    """Yield function with defer inside the generator itself"""
    defer(add, result_ptr, 1000)  # Function-level defer
    i: i32 = 0
    while i < n:
        defer(inc, result_ptr)  # Loop defer
        yield i
        i = i + 1


@compile
def gen_complex_defer(result_ptr: ptr[i32], n: i32) -> i32:
    """Complex yield with nested control flow and defer"""
    defer(add, result_ptr, 10000)  # Function defer
    i: i32 = 0
    while i < n:
        defer(add, result_ptr, 100)  # Loop defer
        if i % 2 == 0:
            defer(inc, result_ptr)  # Conditional defer
            yield i
        else:
            yield i * 10
        i = i + 1


@compile
def gen_seq(n: i32) -> i32:
    """Simple sequence generator"""
    i: i32 = 0
    while i < n:
        yield i
        i = i + 1


@compile
def gen_outer(n: i32) -> i32:
    """Outer generator for nested loop tests"""
    i: i32 = 0
    while i < n:
        yield i
        i = i + 1


@compile
def gen_inner(m: i32) -> i32:
    """Inner generator for nested loop tests"""
    j: i32 = 0
    while j < m:
        yield j
        j = j + 1


@compile
def gen_empty(result_ptr: ptr[i32]) -> i32:
    """Generator that yields nothing"""
    defer(add, result_ptr, 100)
    i: i32 = 0
    while i < 0:  # Never executes
        yield i
        i = i + 1


@compile
def gen_single(result_ptr: ptr[i32]) -> i32:
    """Generator with single yield"""
    defer(add, result_ptr, 100)
    yield 42


# =============================================================================
# Section 1: Defer in yield functions with break/continue
# =============================================================================

@compile
def test_yield_defer_no_break() -> i32:
    """Iterate through all yields, each defer executes at iteration end"""
    result: i32 = 0
    total: i32 = 0
    for x in gen_with_defer_simple(ptr(result), 5):
        total = total + x
    # Defers: 5 (one per iteration)
    # Total: 0+1+2+3+4 = 10
    return result * 100 + total  # 500 + 10 = 510


@compile
def test_yield_defer_with_break() -> i32:
    """Break in yield loop - defer for current iteration should execute"""
    result: i32 = 0
    total: i32 = 0
    for x in gen_with_defer_simple(ptr(result), 10):
        total = total + x
        if x == 3:
            break
    # Iterations: 0, 1, 2, 3 (break)
    # Defers: 4 (including the break iteration)
    # Total: 0+1+2+3 = 6
    return result * 100 + total  # 400 + 6 = 406


@compile
def test_yield_defer_with_continue() -> i32:
    """Continue in yield loop - defer should execute before continue"""
    result: i32 = 0
    total: i32 = 0
    for x in gen_with_defer_simple(ptr(result), 5):
        if x == 2:
            continue
        total = total + x
    # All 5 iterations complete, 5 defers
    # Total: 0+1+3+4 = 8 (skipped 2)
    return result * 100 + total  # 500 + 8 = 508


@compile
def test_yield_defer_nested_break() -> i32:
    """Break from nested if in yield loop"""
    result: i32 = 0
    total: i32 = 0
    for x in gen_with_defer_simple(ptr(result), 10):
        if x > 2:
            if x == 5:
                break
        total = total + x
    # Iterations: 0,1,2,3,4,5(break)
    # Defers: 6
    # Total: 0+1+2+3+4 = 10 (5 not added due to break)
    return result * 100 + total  # 600 + 10 = 610


# =============================================================================
# Section 2: Yield function with internal defer
# =============================================================================

@compile
def test_yield_internal_defer_complete() -> i32:
    """Complete iteration - all internal defers execute"""
    result: i32 = 0
    total: i32 = 0
    for x in gen_internal_defer(ptr(result), 3):
        total = total + x
    # Loop defers: 3
    # Function defer: 1000
    # Total: 0+1+2 = 3
    return result  # 3 + 1000 = 1003


@compile
def test_yield_internal_defer_break() -> i32:
    """Break - function defer should still execute"""
    result: i32 = 0
    total: i32 = 0
    for x in gen_internal_defer(ptr(result), 10):
        total = total + x
        if x == 2:
            break
    # Loop defers: 3 (iterations 0,1,2)
    # Function defer: 1000
    return result  # 3 + 1000 = 1003


@compile
def record_event(trace: ptr[i32], event: i32) -> void:
    """Append a digit so the caller can observe cleanup order and multiplicity."""
    trace[0] = trace[0] * 10 + event


@compile
def traced_producer(trace: ptr[i32]) -> i32:
    defer(record_event, trace, 3)
    yield 1
    record_event(trace, 9)


@compile
def yield_exit_trace(stop: i32) -> i32:
    trace: i32 = 0
    for value in traced_producer(ptr(trace)):
        record_event(ptr(trace), value)
        defer(record_event, ptr(trace), 2)
        if stop:
            break
    else:
        record_event(ptr(trace), 5)
    record_event(ptr(trace), 4)
    return trace


@compile
def returning_producer(trace: ptr[i32], empty: i32) -> i32:
    defer(record_event, trace, 3)
    if empty:
        return
    yield 1
    return


@compile
def producer_return_trace(empty: i32) -> i32:
    trace: i32 = 0
    for value in returning_producer(ptr(trace), empty):
        record_event(ptr(trace), value)
        defer(record_event, ptr(trace), 2)
    else:
        record_event(ptr(trace), 5)
    return trace


@compile
def scoped_producer(trace: ptr[i32]) -> i32:
    with label("producer"):
        defer(record_event, trace, 3)
        yield 1
        record_event(trace, 9)


@compile
def scoped_break_trace() -> i32:
    trace: i32 = 0
    for value in scoped_producer(ptr(trace)):
        record_event(ptr(trace), value)
        defer(record_event, ptr(trace), 2)
        break
    record_event(ptr(trace), 4)
    return trace


@compile
def two_values() -> i32:
    yield 1
    yield 3


@compile
def consumer_trace() -> i32:
    trace: i32 = 0
    for value in two_values():
        record_event(ptr(trace), value)
        defer(record_event, ptr(trace), 2)
    record_event(ptr(trace), 4)
    return trace


@compile
def conditional_consumer_trace(stop: i32) -> i32:
    trace: i32 = 0
    for value in two_values():
        record_event(ptr(trace), value)
        defer(record_event, ptr(trace), 2)
        if stop:
            break
    record_event(ptr(trace), 4)
    return trace


# =============================================================================
# Section 3: Defer with inline functions
# =============================================================================

@inline
def inline_with_defer(result_ptr: ptr[i32], x: i32) -> i32:
    """Inline function that registers defer"""
    defer(inc, result_ptr)
    return x + 10


@inline
def inline_with_early_return(result_ptr: ptr[i32], x: i32) -> i32:
    """Inline function with early return and defer"""
    defer(inc, result_ptr)
    if x > 5:
        return 100
    return x


@inline
def inline_nested_defer(result_ptr: ptr[i32], x: i32) -> i32:
    """Inline function with multiple defers"""
    defer(add, result_ptr, 10)
    if x > 0:
        defer(inc, result_ptr)
    return x * 2


@compile
def test_inline_defer_simple() -> i32:
    """Inline function with defer"""
    result: i32 = 0
    val: i32 = inline_with_defer(ptr(result), 5)
    # Defer executes at inline exit
    return result * 100 + val  # 100 + 15 = 115


@compile
def test_inline_defer_multiple_calls() -> i32:
    """Inline function called multiple times"""
    result: i32 = 0
    a: i32 = inline_with_defer(ptr(result), 0)   # result += 1
    b: i32 = inline_with_defer(ptr(result), 1)   # result += 1
    c: i32 = inline_with_defer(ptr(result), 2)   # result += 1
    # result = 3
    return result * 100 + a + b + c  # 300 + 10 + 11 + 12 = 333


@compile
def test_inline_defer_with_early_return() -> i32:
    """Inline function with early return - defer should execute"""
    result: i32 = 0
    a: i32 = inline_with_early_return(ptr(result), 3)   # returns 3, defer executes
    b: i32 = inline_with_early_return(ptr(result), 10)  # returns 100, defer executes
    # result = 2
    return result * 100 + a + b  # 200 + 3 + 100 = 303


@compile
def test_inline_nested_defer() -> i32:
    """Inline function with conditional defer"""
    result: i32 = 0
    a: i32 = inline_nested_defer(ptr(result), 5)   # defer(+10), defer(+1), return 10
    b: i32 = inline_nested_defer(ptr(result), 0)   # defer(+10), return 0
    # result = 11 + 10 = 21
    return result * 100 + a + b  # 2100 + 10 + 0 = 2110


# =============================================================================
# Section 4: Defer with closures
# =============================================================================

@compile
def test_closure_defer_simple() -> i32:
    """Closure that registers defer"""
    result: i32 = 0
    
    def add_with_defer(x: i32) -> i32:
        defer(inc, ptr(result))
        return x + 10
    
    val: i32 = add_with_defer(5)
    # Closure defer executes at closure exit
    return result * 100 + val  # 100 + 15 = 115


@compile
def test_closure_defer_multiple_calls() -> i32:
    """Closure called multiple times, each call registers defer"""
    result: i32 = 0
    
    def increment_and_defer(x: i32) -> i32:
        defer(inc, ptr(result))
        return x + 1
    
    a: i32 = increment_and_defer(0)   # result += 1
    b: i32 = increment_and_defer(a)   # result += 1
    c: i32 = increment_and_defer(b)   # result += 1
    # result = 3, c = 3
    return result * 100 + c  # 300 + 3 = 303


@compile
def test_closure_defer_with_early_return() -> i32:
    """Closure with early return - defer should execute"""
    result: i32 = 0
    
    def maybe_return_early(x: i32) -> i32:
        defer(inc, ptr(result))
        if x > 5:
            return 100
        return x
    
    a: i32 = maybe_return_early(3)   # returns 3, defer executes
    b: i32 = maybe_return_early(10)  # returns 100, defer executes
    # result = 2
    return result * 100 + a + b  # 200 + 3 + 100 = 303


@compile
def test_closure_defer_nested() -> i32:
    """Nested closure with defer"""
    result: i32 = 0
    
    def outer(x: i32) -> i32:
        defer(add, ptr(result), 10)
        
        def inner(y: i32) -> i32:
            defer(inc, ptr(result))
            return y * 2
        
        return inner(x) + 1
    
    val: i32 = outer(5)
    # inner defer: +1
    # outer defer: +10
    # val = 5*2 + 1 = 11
    return result * 100 + val  # 1100 + 11 = 1111


@compile
def test_closure_in_loop() -> i32:
    """Closure with defer called in loop"""
    result: i32 = 0
    
    def process(x: i32) -> i32:
        defer(inc, ptr(result))
        return x * 2
    
    total: i32 = 0
    for x in gen_seq(5):
        val: i32 = process(x)  # Closure defer executes each call
        total = total + val
    
    # 5 closure calls, 5 defers -> result = 5
    # Total: 0*2 + 1*2 + 2*2 + 3*2 + 4*2 = 20
    return result * 100 + total  # 500 + 20 = 520


# =============================================================================
# Section 5: Defer with linear types - complex control flow
# =============================================================================

@compile
def test_linear_defer_if_else(cond: i32) -> i32:
    """Linear in defer with if/else branches"""
    result: i32 = 0
    t = linear()
    
    if cond > 0:
        defer(consumer, ptr(result), t)
        result = result + 10
    else:
        defer(consumer, ptr(result), t)
        result = result + 20
    
    return result


@compile
def test_linear_defer_nested_if(a: i32, b: i32) -> i32:
    """Linear in defer with nested if"""
    result: i32 = 0
    t = linear()
    
    if a > 0:
        if b > 0:
            defer(consumer, ptr(result), t)
            result = result + 1
        else:
            defer(consumer, ptr(result), t)
            result = result + 2
    else:
        if b > 0:
            defer(consumer, ptr(result), t)
            result = result + 3
        else:
            defer(consumer, ptr(result), t)
            result = result + 4
    
    return result


@compile
def test_linear_defer_loop_conditional() -> i32:
    """Linear created in loop, deferred conditionally"""
    result: i32 = 0
    
    for i in [1, 2, 3, 4, 5]:
        t = linear()
        if i % 2 == 1:
            defer(consumer, ptr(result), t)
        else:
            consume(t)  # Consume directly for even numbers
            result = result + 10
    
    # Odd iterations (1,3,5): defer -> result += 1 each = 3
    # Even iterations (2,4): consume directly, result += 10 each = 20
    return result  # 3 + 20 = 23


@compile
def test_linear_defer_early_return(cond: i32) -> i32:
    """Linear in defer with early return"""
    result: i32 = 0
    t = linear()
    defer(consumer, ptr(result), t)
    
    if cond > 0:
        return 100  # Defer executes before return
    
    result = result + 50
    return result  # Defer executes before return


@compile
def test_linear_defer_goto(cond: i32) -> i32:
    """Linear in defer with goto"""
    result: i32 = 0
    t = linear()
    
    with label("main"):
        if cond > 0:
            defer(consumer, ptr(result), t)
            goto_end("main")
        else:
            defer(consumer, ptr(result), t)
        
        result = result + 100
    
    return result


# =============================================================================
# Section 6: Complex nested scenarios
# =============================================================================

@compile
def test_yield_complex_defer_complete() -> i32:
    """Complete iteration of complex yield"""
    result: i32 = 0
    total: i32 = 0
    for x in gen_complex_defer(ptr(result), 4):
        total = total + x
    # i=0: even, defer(inc), yield 0, loop defer(100) -> result += 101
    # i=1: odd, yield 10, loop defer(100) -> result += 100
    # i=2: even, defer(inc), yield 2, loop defer(100) -> result += 101
    # i=3: odd, yield 30, loop defer(100) -> result += 100
    # Function defer: +10000
    # Total result: 101+100+101+100+10000 = 10402
    # Total values: 0+10+2+30 = 42
    return result * 1000 + total  # 10402000 + 42


@compile
def test_yield_complex_defer_break() -> i32:
    """Break in complex yield"""
    result: i32 = 0
    total: i32 = 0
    for x in gen_complex_defer(ptr(result), 10):
        total = total + x
        if x >= 20:
            break
    # i=0: yield 0, defers -> 101
    # i=1: yield 10, defers -> 100
    # i=2: yield 2, defers -> 101
    # i=3: yield 30, break, defers -> 100
    # Function defer: +10000
    # Result: 101+100+101+100+10000 = 10402
    # Total: 0+10+2+30 = 42
    return result


@compile
def test_defer_in_nested_yield_loops() -> i32:
    """Defer in nested yield loops"""
    result: i32 = 0
    
    for i in gen_outer(3):
        defer(inc, ptr(result))  # Outer loop defer
        for j in gen_inner(2):
            defer(inc, ptr(result))  # Inner loop defer
    
    # Outer: 3 iterations, 3 defers
    # Inner: 3 * 2 = 6 iterations, 6 defers
    # Total defers: 9
    return result


@compile
def test_linear_in_yield_loop() -> i32:
    """Linear type created and consumed in yield loop"""
    result: i32 = 0
    
    for x in gen_seq(5):
        t = linear()
        defer(consumer, ptr(result), t)
    
    return result  # 5 defers executed


@compile
def test_defer_goto_in_yield_loop() -> i32:
    """Goto with defer in yield loop"""
    result: i32 = 0
    
    with label("loop_region"):
        for x in gen_seq(10):
            defer(inc, ptr(result))
            if x == 3:
                goto_end("loop_region")
    
    return result  # 4 defers (0,1,2,3 including the goto iteration)


@compile
def test_multiple_defer_sources() -> i32:
    """Multiple sources of defer: function, closure, loop"""
    result: i32 = 0
    
    defer(add, ptr(result), 1000)  # Function defer
    
    def helper(x: i32) -> i32:
        defer(add, ptr(result), 100)  # Closure defer
        return x + 1
    
    for i in [1, 2, 3]:
        defer(inc, ptr(result))  # Loop defer
        val: i32 = helper(i)
    
    # Loop defers: 3 * 1 = 3
    # Closure defers: 3 * 100 = 300
    # Function defer: 1000 (after return value captured)
    return result  # 3 + 300 = 303 (function defer after)


@compile
def test_defer_with_break_continue_else(mode: i32) -> i32:
    """Defer with break, continue, and else clause"""
    result: i32 = 0
    
    for x in gen_seq(5):
        defer(inc, ptr(result))
        if mode == 1:
            if x == 2:
                break
        elif mode == 2:
            if x == 2:
                continue
    else:
        result = result + 100
    
    return result


# =============================================================================
# Section 7: Edge cases
# =============================================================================

@compile
def test_defer_empty_yield() -> i32:
    """Defer in yield that yields nothing"""
    result: i32 = 0
    
    for x in gen_empty(ptr(result)):
        result = result + x
    
    # No iterations, but function defer should execute
    return result  # 100


@compile
def test_defer_single_yield() -> i32:
    """Defer with single yield"""
    result: i32 = 0
    
    total: i32 = 0
    for x in gen_single(ptr(result)):
        total = total + x
    
    return result * 1000 + total  # 100000 + 42 = 100042


@compile
def test_defer_deeply_nested_goto() -> i32:
    """Defer with deeply nested goto"""
    result: i32 = 0
    
    defer(add, ptr(result), 10000)  # scope 0
    
    with label("outer"):
        defer(add, ptr(result), 1000)  # scope 1
        with label("middle"):
            defer(add, ptr(result), 100)  # scope 2
            with label("inner"):
                defer(add, ptr(result), 10)  # scope 3
                goto_end("outer")  # Jump from scope 3 to exit outer
    
    result = result + 1  # Reached after exiting outer
    
    return result  # 10+100+1000 = 1110, +1 = 1111 (func defer after return)


@compile
def test_defer_multiple_labels(code: i32) -> i32:
    """Defer with multiple goto targets"""
    result: i32 = 0
    
    defer(add, ptr(result), 1000)
    
    with label("main"):
        if code == 1:
            defer(inc, ptr(result))
            goto("label1")
        elif code == 2:
            defer(add, ptr(result), 10)
            goto("label2")
        else:
            defer(add, ptr(result), 100)
            goto("label3")
        
        with label("label1"):
            result = result + 1
            goto_end("main")
        
        with label("label2"):
            result = result + 2
            goto_end("main")
        
        with label("label3"):
            result = result + 3
    
    return result


# =============================================================================
# Test class
# =============================================================================

class TestDeferAdvanced(DeferredTestCase):
    """Advanced tests for defer with inline/closure/yield/linear"""
    
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        flush_all_pending_outputs()
    
    # Section 1: Defer in yield functions with break/continue
    def test_yield_defer_no_break(self):
        """Yield with defer - complete iteration"""
        result = test_yield_defer_no_break()
        self.assertEqual(result, 510)  # 5 defers * 100 + sum(0..4)
    
    def test_yield_defer_with_break(self):
        """Yield with defer - break"""
        result = test_yield_defer_with_break()
        self.assertEqual(result, 406)  # 4 defers * 100 + sum(0..3)
    
    def test_yield_defer_with_continue(self):
        """Yield with defer - continue"""
        result = test_yield_defer_with_continue()
        self.assertEqual(result, 508)  # 5 defers * 100 + sum(0,1,3,4)
    
    def test_yield_defer_nested_break(self):
        """Yield with defer - nested break"""
        result = test_yield_defer_nested_break()
        self.assertEqual(result, 610)  # 6 defers * 100 + sum(0..4)
    
    # Section 2: Yield function with internal defer
    def test_yield_internal_defer_complete(self):
        """Yield internal defer - complete"""
        result = test_yield_internal_defer_complete()
        self.assertEqual(result, 1003)
    
    def test_yield_internal_defer_break(self):
        """Yield internal defer - break"""
        result = test_yield_internal_defer_break()
        self.assertEqual(result, 1003)
    
    def test_yield_break_skips_producer_tail_and_else(self):
        # Check exactly-once cleanup separately from its position in the trace.
        self.assertCountEqual(str(int(yield_exit_trace(1))), '1234')

    def test_yield_break_with_explicit_producer_scope(self):
        self.assertEqual(scoped_break_trace(), 1234)

    def test_yield_break_cleans_up_before_next_statement(self):
        self.assertEqual(yield_exit_trace(1), 1234)

    def test_yield_exhaustion_cleans_up_before_else(self):
        self.assertEqual(yield_exit_trace(0), 129354)

    def test_producer_return_cleans_up_before_else(self):
        self.assertEqual(producer_return_trace(1), 35)
        self.assertEqual(producer_return_trace(0), 1235)

    def test_consumer_defer_with_conditional_break(self):
        self.assertEqual(conditional_consumer_trace(0), 12324)
        self.assertEqual(conditional_consumer_trace(1), 124)

    def test_consumer_defer_without_break_runs_each_iteration(self):
        self.assertEqual(consumer_trace(), 12324)

    # Section 3: Defer with inline functions
    def test_inline_defer_simple(self):
        """Inline with defer - simple"""
        result = test_inline_defer_simple()
        self.assertEqual(result, 115)  # 1*100 + 15
    
    def test_inline_defer_multiple_calls(self):
        """Inline with defer - multiple calls"""
        result = test_inline_defer_multiple_calls()
        # 3 inline calls, each with 1 defer = 3 defers total
        self.assertEqual(result, 333)  # 3*100 + 33
    
    def test_inline_defer_with_early_return(self):
        """Inline with defer - early return"""
        result = test_inline_defer_with_early_return()
        # 2 inline calls, each with 1 defer, but early return case has extra defer
        self.assertEqual(result, 303)  # 3*100 + 3 (a=3, b=100)
    
    def test_inline_nested_defer(self):
        """Inline with conditional defer"""
        result = test_inline_nested_defer()
        # a: x=5 > 0, so defer(+10) and defer(+1), return 10
        # b: x=0, so only defer(+10), return 0
        # result = 11 + 10 = 21
        self.assertEqual(result, 2110)  # 21*100 + 10
    
    # Section 4: Defer with closures
    def test_closure_defer_simple(self):
        """Closure with defer - simple"""
        result = test_closure_defer_simple()
        self.assertEqual(result, 115)  # 1*100 + 15
    
    def test_closure_defer_multiple_calls(self):
        """Closure with defer - multiple calls"""
        result = test_closure_defer_multiple_calls()
        # 3 closure calls, each with 1 defer = 3 defers total
        self.assertEqual(result, 303)  # 3*100 + 3
    
    def test_closure_defer_with_early_return(self):
        """Closure with defer - early return"""
        result = test_closure_defer_with_early_return()
        # 2 closure calls, each with 1 defer, but early return case has extra defer
        self.assertEqual(result, 303)  # 3*100 + 3
    
    def test_closure_defer_nested(self):
        """Closure with defer - nested"""
        result = test_closure_defer_nested()
        # Nested closures: inner defer + outer defer
        self.assertEqual(result, 1111)  # 11*100 + 11
    
    def test_closure_in_loop(self):
        """Closure with defer in loop"""
        result = test_closure_in_loop()
        # 5 closure calls in loop = 5 defers
        self.assertEqual(result, 520)  # 5*100 + 20
    
    # Section 5: Defer with linear types
    def test_linear_defer_if_else_true(self):
        """Linear defer if/else - true branch"""
        result = test_linear_defer_if_else(1)
        self.assertEqual(result, 11)  # 10 + 1 (defer)
    
    def test_linear_defer_if_else_false(self):
        """Linear defer if/else - false branch"""
        result = test_linear_defer_if_else(0)
        self.assertEqual(result, 21)  # 20 + 1 (defer)
    
    def test_linear_defer_nested_if(self):
        """Linear defer nested if"""
        self.assertEqual(test_linear_defer_nested_if(1, 1), 2)   # 1 + 1
        self.assertEqual(test_linear_defer_nested_if(1, 0), 3)   # 2 + 1
        self.assertEqual(test_linear_defer_nested_if(0, 1), 4)   # 3 + 1
        self.assertEqual(test_linear_defer_nested_if(0, 0), 5)   # 4 + 1
    
    def test_linear_defer_loop_conditional(self):
        """Linear defer loop conditional"""
        result = test_linear_defer_loop_conditional()
        self.assertEqual(result, 23)  # 3 odd defers + 20 even direct
    
    def test_linear_defer_early_return_true(self):
        """Linear defer early return - true"""
        result = test_linear_defer_early_return(1)
        self.assertEqual(result, 100)  # Early return, defer executes after
    
    def test_linear_defer_early_return_false(self):
        """Linear defer early return - false"""
        result = test_linear_defer_early_return(0)
        self.assertEqual(result, 50)  # Normal return, defer executes after
    
    def test_linear_defer_goto_true(self):
        """Linear defer goto - true"""
        result = test_linear_defer_goto(1)
        self.assertEqual(result, 1)  # Goto skips +100, defer executes
    
    def test_linear_defer_goto_false(self):
        """Linear defer goto - false"""
        result = test_linear_defer_goto(0)
        self.assertEqual(result, 101)  # +100, then defer
    
    # Section 6: Complex nested scenarios
    def test_yield_complex_defer_complete(self):
        """Complex yield defer - complete"""
        result = test_yield_complex_defer_complete()
        self.assertEqual(result, 10402042)
    
    def test_yield_complex_defer_break(self):
        """Complex yield defer - break"""
        result = test_yield_complex_defer_break()
        self.assertEqual(result, 10402)
    
    def test_defer_in_nested_yield_loops(self):
        """Defer in nested yield loops"""
        result = test_defer_in_nested_yield_loops()
        self.assertEqual(result, 9)  # 3 outer + 6 inner
    
    def test_linear_in_yield_loop(self):
        """Linear in yield loop"""
        result = test_linear_in_yield_loop()
        self.assertEqual(result, 5)
    
    def test_defer_goto_in_yield_loop(self):
        """Defer goto in yield loop"""
        result = test_defer_goto_in_yield_loop()
        self.assertEqual(result, 4)
    
    def test_multiple_defer_sources(self):
        """Multiple defer sources"""
        result = test_multiple_defer_sources()
        # 3 loop defers + 3 closure defers = 6 total, but closure defers are 100 each
        # Loop defers: 3 * 1 = 3
        # Closure defers: 3 * 100 = 300
        # Total = 303 (function defer executes after return value captured)
        self.assertEqual(result, 303)
    
    def test_defer_break_continue_else_break(self):
        """Defer with break - else skipped"""
        result = test_defer_with_break_continue_else(1)
        self.assertEqual(result, 3)  # 3 defers, no else
    
    def test_defer_break_continue_else_continue(self):
        """Defer with continue - else executes"""
        result = test_defer_with_break_continue_else(2)
        self.assertEqual(result, 105)  # 5 defers + 100 else
    
    def test_defer_break_continue_else_normal(self):
        """Defer normal - else executes"""
        result = test_defer_with_break_continue_else(0)
        self.assertEqual(result, 105)  # 5 defers + 100 else
    
    # Section 7: Edge cases
    def test_defer_empty_yield(self):
        """Defer with empty yield"""
        result = test_defer_empty_yield()
        self.assertEqual(result, 100)
    
    def test_defer_single_yield(self):
        """Defer with single yield"""
        result = test_defer_single_yield()
        self.assertEqual(result, 100042)
    
    def test_defer_deeply_nested_goto(self):
        """Defer with deeply nested goto"""
        result = test_defer_deeply_nested_goto()
        self.assertEqual(result, 1111)  # 10+100+1000+1, func defer after
    
    def test_defer_multiple_labels_code1(self):
        """Defer multiple labels - code 1"""
        result = test_defer_multiple_labels(1)
        # Branch defer (1) at goto, then label1: +1
        self.assertEqual(result, 2)  # 1 + 1
    
    def test_defer_multiple_labels_code2(self):
        """Defer multiple labels - code 2"""
        result = test_defer_multiple_labels(2)
        # Branch defer (10) at goto, then label2: +2
        self.assertEqual(result, 12)  # 10 + 2
    
    def test_defer_multiple_labels_code3(self):
        """Defer multiple labels - code 3"""
        result = test_defer_multiple_labels(3)
        self.assertEqual(result, 103)  # 100 defer + 3


if __name__ == '__main__':
    unittest.main()
