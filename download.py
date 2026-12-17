"""Fetch exactly the public OpenML snapshots used for this analysis."""

import hashlib
from pathlib import Path
from subprocess import run

FILES = {
    "freq": (41214, "aead80a9ac68baf2c78fc1beaa287441d88d06cc11be60a1f226784d164c6dd7"),
    "sev": (41215, "c721d570c42eeaf4a70cc12f4c1e04095a6046f6cdbc01fad919274879783e60"),
}


def prepare():
    Path("data").mkdir(exist_ok=True)
    for name, (number, digest) in FILES.items():
        file = Path(f"data/{name}.pq")
        candidate = file if file.exists() else file.with_suffix(".part")
        if not file.exists():
            run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    f"https://data.openml.org/datasets/0004/{number}/dataset_{number}.pq",
                    "-o",
                    str(candidate),
                ],
                check=True,
            )
        if hashlib.sha256(candidate.read_bytes()).hexdigest() != digest:
            raise ValueError(
                f"Unexpected snapshot: {candidate}. Check OpenML before replacing."
            )
        if candidate != file:
            candidate.replace(file)


if __name__ == "__main__":
    prepare()
