"""Validate numerical output from the small GPU smoke simulation."""

import json
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    output_dir = Path(sys.argv[1])
    expected_shapes = {
        "fenergy.npy": (3,),
        "s.npy": (3,),
        "s_jb.npy": (3,),
        "x.npy": (13, 19),
        "y.npy": (13, 19),
    }

    for filename, expected_shape in expected_shapes.items():
        values = np.load(output_dir / filename)
        if values.shape != expected_shape:
            raise SystemExit(
                f"{filename} has shape {values.shape}, expected {expected_shape}"
            )
        if not np.isfinite(values).all():
            raise SystemExit(f"{filename} contains non-finite values")

    energies = np.load(output_dir / "fenergy.npy")
    if not np.any(np.abs(energies) > 0):
        raise SystemExit("smoke simulation produced only zero energies")

    convergence = json.loads((output_dir.parent / "convergence.json").read_text())
    if convergence["converged"] is not True or len(convergence["stages"]) != 1:
        raise SystemExit("smoke simulation did not report convergence")
    stage = convergence["stages"][0]
    if (
        stage["termination_reason"] != "converged"
        or stage["iterations_completed"] != 1
        or len(stage["history"]) != 1
    ):
        raise SystemExit("smoke simulation did not stop at the first outer iteration")

    for frame in range(3):
        for filename in ("u_1.npy", "v_1.npy", "u_2.npy", "v_2.npy"):
            values = np.load(output_dir / str(frame) / filename)
            if values.shape != (13, 19) or not np.isfinite(values).all():
                raise SystemExit(f"invalid field data in frame {frame}/{filename}")

    print("GPU smoke output is finite and has the expected shapes")


if __name__ == "__main__":
    main()
