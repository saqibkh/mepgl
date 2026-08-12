"""Validate numerical output from the small GPU smoke simulation."""

from pathlib import Path
import sys

import numpy as np


def main() -> None:
    output_dir = Path(sys.argv[1])
    expected_shapes = {
        "fenergy.npy": (3,),
        "s.npy": (3,),
        "s_jb.npy": (3,),
        "x.npy": (17, 17),
        "y.npy": (17, 17),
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

    for frame in range(3):
        for filename in ("u_1.npy", "v_1.npy", "u_2.npy", "v_2.npy"):
            values = np.load(output_dir / str(frame) / filename)
            if values.shape != (17, 17) or not np.isfinite(values).all():
                raise SystemExit(f"invalid field data in frame {frame}/{filename}")

    print("GPU smoke output is finite and has the expected shapes")


if __name__ == "__main__":
    main()
