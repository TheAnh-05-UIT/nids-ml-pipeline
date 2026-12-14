"""Create the 48-tensor fixture and run two CNN rounds on owned loopback services."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SDK_MODULES = {"sn": "sn_mvp/api.py", "sl": "sl_runtime/__init__.py",
               "swop": "swop/controller.py", "user_tf": "user_tf/exchange.py"}


def main():
    """Resolve the supplied SDK paths and run the synthetic two-client fixture with local services."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--service-python", required=True, type=Path)
    for role in SDK_MODULES:
        parser.add_argument(f"--{role.replace('_', '-')}-source", required=True, type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,54}", args.run_name):
        parser.error("--run-name must use lowercase letters, numbers or hyphens")
    service = args.service_python.resolve()
    if not service.is_file():
        parser.error("--service-python must point to an existing Python executable")
    sources = {role: getattr(args, f"{role}_source").resolve() for role in SDK_MODULES}
    for role, path in sources.items():
        if not (path / SDK_MODULES[role]).is_file():
            parser.error(f"Missing reviewed package at --{role.replace('_', '-')}-source")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(sources["user_tf"]), env.get("PYTHONPATH"))))
    for name in ("TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS", "OMP_NUM_THREADS"):
        env.setdefault(name, "1")
    probe = subprocess.run([str(service), "-B", "-c", "import fastapi, uvicorn, httpx"], cwd=ROOT, env=env)
    if probe.returncode:
        parser.error("Service Python must import FastAPI, Uvicorn and HTTPX")
    fixture = f"{args.run_name}-fixture"
    output = ROOT / "artifacts" / "runs" / args.run_name
    if output.exists():
        parser.error("Run output exists; select a fresh --run-name")
    subprocess.run([sys.executable, "-B", "examples/create_loopback_fixture.py", "--run-name", fixture],
                   cwd=ROOT, env=env, check=True)
    dataset = output.parent / fixture / "artifacts" / "runs" / "dataset"
    command = [sys.executable, "-B", "tests/run_cnn_swarm_integration.py",
               "--service-python", str(service), "--dataset", str(dataset), "--output", str(output)]
    for role in ("sn", "sl", "swop"):
        command.extend([f"--{role}-source", str(sources[role])])
    return subprocess.run(command, cwd=ROOT, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
