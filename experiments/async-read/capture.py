"""Build the one-run CUPTI probe and execute it in its own service."""

import argparse
import subprocess
import sys
import sysconfig
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--cuda",
        type=Path,
        default=Path(sysconfig.get_path("platlib")) / "nvidia/cu13",
        help="CUDA 13 directory with include/cupti.h and lib/libcupti.so.13",
    )
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    lib = args.cuda.resolve() / "lib"
    args.out.mkdir(parents=True, exist_ok=False)
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-fPIC",
            "-shared",
            "-I" + str(args.cuda / "include"),
            str(here / "activity.cc"),
            "-Wl,-rpath," + str(lib),
            str(lib / "libcupti.so.13"),
            "-o",
            str(args.out / "activity.so"),
        ],
        check=True,
    )
    subprocess.run(
        [sys.executable, "-Bu", str(here / "driver.py"), str(args.model), str(args.out), "--trace"],
        check=True,
    )


if __name__ == "__main__":
    main()
