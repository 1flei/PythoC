import sys
sys.path.insert(0, 'artifacts')
import host
assert 'pythoc' not in sys.modules
assert not hasattr(host, 'adapter_address')
assert not hasattr(host, 'install_runtime')
assert type(host.add(40)) is int and host.add(40) == 42
assert host.add(b=40, a=2) == 42
assert host.do_nothing() is None
assert host.has_name() is False and host.has_name(b'a') is True
assert host.double(1.5) == 3.0
for args, exc in [((), TypeError), ((1, 2, 3), TypeError),
                  ((None,), TypeError), ((1 << 40,), OverflowError)]:
    try:
        host.add(*args)
    except exc:
        continue
    raise AssertionError(args)
