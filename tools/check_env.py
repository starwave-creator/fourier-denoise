"""Print the Python and NumPy versions available to this package.

Exit code 0 when NumPy can be imported, 1 otherwise.
"""

import platform
import sys


def main() -> int:
    print(f"Python {platform.python_version()} ({sys.executable})")
    try:
        import numpy
    except ImportError:
        print("NumPy: not available")
        return 1
    print(f"NumPy {numpy.__version__}")
    try:
        import rawpy  # noqa: F401
        print(f"rawpy {rawpy.__version__} (optional)")
    except ImportError:
        print("rawpy: not installed (optional, only needed for your own raw files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
