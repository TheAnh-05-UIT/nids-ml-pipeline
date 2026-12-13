"""Run unittest modules in separate Python processes to isolate RSS and imports."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--pattern", default="test_*.py")
    args = parser.parse_args()
    modules = sorted((ROOT / "tests").glob(args.pattern))
    if not modules:
        parser.error("No test modules match the requested pattern")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    for name in ("TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS", "OMP_NUM_THREADS"):
        env.setdefault(name, "1")

    def run(module):
        return subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-p", module.name, "-v"],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace",
        )

    exit_status = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for module, result in zip(modules, pool.map(run, modules), strict=True):
            print(f"\n=== {module.name} exit={result.returncode} ===", flush=True)
            print(result.stdout, end="", flush=True)
            exit_status |= int(result.returncode != 0)
    return exit_status


if __name__ == "__main__":
    raise SystemExit(main())
