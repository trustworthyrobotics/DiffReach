"""Fetch the two optional ARCH-COMP 2025 benchmark controllers."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


DIRECTORY = Path(__file__).resolve().parents[2] / "models/controllers/ct_ctl"
BASE_URL = (
    "https://raw.githubusercontent.com/verivital/ARCH-COMP2025/"
    "7ed57810ab679ed6c757d330cb9647a52c2e579d/benchmarks/"
)
MODELS = {
    "cartpole.onnx": (
        "CartPole/model.onnx",
        "ac10c817c994e8ee84dbf44ceffcf7380b7878ea467d2d17ff9fa38eee249529",
    ),
    "single_pendulum.onnx": (
        "Single_Pendulum/controller_single_pendulum.onnx",
        "f855ee789c5f360bb1ba8722ded4226d955876a422b61ba3aca8d71eaa621227",
    ),
}


def download_controllers():
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    for name, (source, digest) in MODELS.items():
        path = DIRECTORY / name
        if path.exists():
            if sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected contents in {path}. Move it aside before retrying.")
        else:
            with urlopen(BASE_URL + source, timeout=30) as response:
                data = response.read()
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {name}. Download discarded.")
            with path.open("xb") as output:
                output.write(data)
        print(f"Verified {path}")


if __name__ == "__main__":
    try:
        download_controllers()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Could not install ARCH-COMP controllers. {exc}") from exc
