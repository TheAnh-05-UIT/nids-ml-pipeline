"""Create a tiny synthetic mapped-flow HDF5 fixture for the loopback test."""

import argparse
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


def main():
    """Create a fresh synthetic dataset and job inputs for the two-client loopback example."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True, help="A fresh directory name under artifacts/runs")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", args.run_name):
        parser.error("--run-name must use lowercase letters, numbers or hyphens")
    runs = ROOT / "artifacts" / "runs"
    if any(path.is_symlink() for path in (runs, runs.parent)):
        parser.error("The fixture output root must not use symlinks")
    runs.mkdir(parents=True, exist_ok=True)
    workspace = runs / args.run_name
    workspace.mkdir()
    output = workspace / "artifacts" / "runs" / "dataset"
    output.parent.mkdir(parents=True)

    sys.path.insert(0, str(ROOT / "tests"))
    from test_demo_pipeline import FixtureDecoder, build_dataset, mapping_fixture

    normal = mapping_fixture(workspace, "normal", 0)
    attack = mapping_fixture(workspace, "attack", 1)
    with patch("nids_ml.data.demo.DemoDecoder", FixtureDecoder):
        manifest = build_dataset(normal, attack, workspace, output,
                                 tshark="SYNTHETIC", tshark_sha256="0" * 64)
    print(json.dumps({"kind": "synthetic_fixture", "samples": manifest["samples"],
                      "dataset": output.relative_to(ROOT).as_posix()}))


if __name__ == "__main__":
    main()
