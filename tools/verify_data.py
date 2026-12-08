"""Check the crops against their manifest before any computation.

Checks: every file exists, has the exact byte size, the declared shape and
dtype, black level 512 and white level 16383, and raw values inside
[0, white]. Prints one line per problem and exits with 1 if there is any.

Usage: python tools/verify_data.py [--data DIR]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fourier_denoise.datacheck import check_data  # noqa: E402
from fourier_denoise.io import data_dir_from  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="folder with manifest.json and crops/ (default: data/sid-crops)")
    args = parser.parse_args()
    report = check_data(data_dir_from(args.data))
    for problem in report["problems"]:
        print("PROBLEM:", problem)
    print(f"Crops checked: {report['crops_checked']}; scenes: {report['scenes']}; problems: {len(report['problems'])}")
    return 0 if not report["problems"] else 1


if __name__ == "__main__":
    sys.exit(main())
