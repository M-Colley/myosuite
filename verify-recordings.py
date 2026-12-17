import hashlib
import json
import os
import pickle
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    names = {
        "myoFingerPoseFixed-v0.pkl": 100,
        "myoFingerPoseRandom-v0.pkl": 100,
        "myoChallengeBaodingP2-v1.pkl": 200,
    }
    expected_dependencies = {
        "gymnasium": "1.4.0",
        "mujoco": "3.11.0",
        "myo-sim": "0.2.5",
        "numpy": "2.4.6",
        "scipy": "1.17.1",
        "pytest": "9.2.0",
    }
    dependencies = {package: version(package) for package in expected_dependencies}
    assert dependencies == expected_dependencies, dependencies
    assert platform.python_version() == "3.11.18", platform.python_version()
    assert platform.libc_ver() == ("glibc", "2.43"), platform.libc_ver()
    provenance = {
        "source": "dbfe9892cdaad23be77c19096b4de59ec3a4c26f",
        "proposed": "8773949ca4cf00159338d41632c9563b79a3da15",
        "image": os.environ.get("ImageOS"),
        "image_version": os.environ.get("ImageVersion"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "libc": platform.libc_ver(),
        "cpu": subprocess.check_output(["lscpu"], text=True),
        "dependencies": dependencies,
        "records": {},
    }
    for name, expected_length in names.items():
        old = Path("capture/myosuite/tests/parity_baselines") / name
        new = Path("recordings") / name
        proposed = Path("proposed/myosuite/tests/parity_baselines") / name
        assert old.read_bytes() == proposed.read_bytes(), name
        before = pickle.loads(old.read_bytes())
        after = pickle.loads(new.read_bytes())
        assert len(before) == len(after) == expected_length, name
        for index, (original, regenerated) in enumerate(
            zip(before, after, strict=True)
        ):
            np.testing.assert_array_equal(original["action"], regenerated["action"])
            for field in ("episode_np_state", "terminated", "truncated"):
                assert original[field] == regenerated[field], (name, index, field)
            assert original["obs"].shape == regenerated["obs"].shape, (name, index)
            assert np.isfinite(regenerated["obs"]).all() and np.isfinite(
                regenerated["rwd"]
            )
        provenance["records"][name] = {
            "length": expected_length,
            "original_sha256": sha256(old),
            "regenerated_sha256": sha256(new),
        }
    metadata = json.dumps(provenance, indent=2) + "\n"
    Path("recordings/provenance.json").write_text(metadata, encoding="utf-8")
    print(metadata)


if __name__ == "__main__":
    main()
