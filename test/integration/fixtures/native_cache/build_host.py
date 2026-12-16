import inspect

from pythoc import (compile, compile_to_python_extension, f64, bool,
                    i32, i8, ptr, nullptr, void)


@compile
def add(a: i32, b: i32 = 2) -> i32:
    return a + b


@compile
def has_name(name: ptr[i8] = nullptr) -> bool:
    return name != nullptr


@compile
def double(x: f64) -> f64:
    return x + x


@compile
def do_nothing() -> void:
    pass


assert 'standalone' not in inspect.signature(compile_to_python_extension).parameters
compile_to_python_extension('add', has_name, double, do_nothing,
                            module_name='host')
