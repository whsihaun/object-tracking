"""Tiny test runner used by tests/test_track_*.py (no pytest on the Orin)."""
import sys
import traceback


def run(g) -> None:
    tests = [(n, f) for n, f in sorted(g.items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:                          # noqa: BLE001
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
