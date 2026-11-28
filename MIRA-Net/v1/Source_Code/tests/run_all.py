import importlib
import pkgutil
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def discover_modules(selected):
    names = []
    package_dir = Path(__file__).resolve().parent
    for module in pkgutil.iter_modules([str(package_dir)]):
        if module.name.startswith("test_") and (not selected or module.name in selected):
            names.append(module.name)
    return sorted(names)


def main(argv):
    selected = set(argv)
    passed = 0
    failed = 0
    for name in discover_modules(selected):
        module = importlib.import_module("tests." + name)
        for attribute in sorted(dir(module)):
            if not attribute.startswith("test_"):
                continue
            function = getattr(module, attribute)
            if not callable(function):
                continue
            started = time.time()
            try:
                function()
            except Exception:
                failed += 1
                print("FAIL  %s.%s" % (name, attribute))
                traceback.print_exc()
            else:
                passed += 1
                print("PASS  %s.%s (%.1fs)" % (name, attribute, time.time() - started))
    print("passed=%d failed=%d" % (passed, failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
