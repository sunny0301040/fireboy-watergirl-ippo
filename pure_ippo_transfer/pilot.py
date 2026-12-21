"""Recreate the recorded Pure IPPO environment without replacing any main files."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
BASE = "b0c8fa54a63ab34c987fd21287f20ec3b2c60f8f"
RUNS = {
    "wait9": ("20261220_wait9_s2037_b", [7]),
    "run10": ("20261220_run10_s2038", [16]),
    "run11": ("20261221_run11_s2039_b", [8, 13]),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def exact_source(raw, digest):
    """Git normalizes line endings. Accept only an exact match to the recorded bytes."""
    lf = raw.replace(b"\r\n", b"\n")
    for data in (raw, lf, lf.replace(b"\n", b"\r\n"), lf.removesuffix(b"\n") + b"\r\n", lf + b"\r\n"):
        if sha(data) == digest:
            return data
    raise ValueError("Unrecognized training source: expected " + digest)


def prepare(work):
    hashes = read(ROOT / "results/run11/protocol.json")["sources"]
    snapshot = subprocess.check_output(
        ["git", "-c", "core.autocrlf=false", "archive", "--format=zip", BASE, "*.py", "*.js", "parsed_level/level_map.json"],
        cwd=ROOT.parent,
    )
    with zipfile.ZipFile(io.BytesIO(snapshot)) as z:
        for path in z.namelist():
            if "/" in path and path != "parsed_level/level_map.json":
                continue
            target = work / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(path))
    for name in (ROOT / "archive").iterdir():
        if name.suffix in (".py", ".json"):
            shutil.copyfile(name, work / name.name)
    for name, digest in hashes.items():
        target = work / name
        if not target.resolve().is_relative_to(work.resolve()):
            raise ValueError(name)
        target.write_bytes(exact_source(target.read_bytes(), digest))
    for tag, (folder, updates) in RUNS.items():
        data = ROOT / "results" / tag
        dest = work / "experiments/pure_ippo_from_scratch" / folder
        ck = dest / "train/checkpoints"
        ck.mkdir(parents=True)
        for name in ("locked.json", "protocol.json"):
            shutil.copyfile(data / name, dest / name)
        for update in updates:
            stem = f"u{update:03}"
            model = ROOT / "models" / tag / stem
            for ext in (".json", ".pt"):
                shutil.copyfile(model.with_suffix(ext), ck / (stem + ext))
            if sha((ck / (stem + ".pt")).read_bytes()) != read(ck / (stem + ".json"))["sha256"]:
                raise ValueError(f"Checkpoint mismatch: {tag}/{stem}")
        if tag == "wait9":
            (dest / "test").mkdir()
            shutil.copyfile(data / "test/episodes.csv", dest / "test/episodes.csv")
            shutil.copyfile(data / "test/s2_greedy_actions.csv", dest / "test/actions.csv")


def verify(root):
    # Called in a new process in the temporary workspace. No browser or PPO updates.
    from run11_b import load9, load10, load11, digest, ROLES
    for tag, loader in (("wait9", load9), ("run10", load10), ("run11", load11)):
        data = root / "results" / tag
        lock = read(data / "locked.json")
        for u in RUNS[tag][1]:
            source = lock if u == lock["checkpoint"] else read(data / "case113/audit.json")
            model = loader(u)
            if digest(model) != source["weights"]:
                raise ValueError(f"Weight mismatch: {tag} U{u:03}")
            objects = [obj for r in ROLES for obj in
                       (model.models[r].actor, model.models[r].critic, model.optimizers[r])]
            if len({id(o) for o in objects}) != 6:
                raise ValueError("Agents share trainable modules")
            print(tag, u, "verified")
        with (data / "test/episodes.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if tag == "wait9":
            group = [r for r in rows if r["experiment"] == "primary" and r["model"] == tag
                     and r["stage"] == "2" and r["policy"] == "sample"]
            if len(group) != 30 or sum(int(r["skill"]) for r in group) != 2:
                raise ValueError("Local S2 count mismatch")
            continue
        first = lock["test"]
        with (data / "analysis/full.csv").open(encoding="utf-8-sig", newline="") as f:
            summary = list(csv.DictReader(f))
        if len(rows) != 62 or len(summary) != 4 or not read(data / "test/audit.json")["unchanged"]:
            raise ValueError(tag)
        for ref in summary:
            g = [x for x in rows if x["model"] == ref["model"] and x["policy"] == ref["policy"]]
            count = 30 if ref["policy"] == "sample" else 1
            if sorted(int(x["seed"]) for x in g) != list(range(first, first + count)):
                raise ValueError("Test seed mismatch")
            if any(x["reset_frames"] != "0" or x["mode"] != "full" for x in g):
                raise ValueError("Expected unassisted original spawn")
            for key in ("win", "both", "both2", "fireboy", "watergirl", "fbank2", "wbank2", "death"):
                if sum(int(x[key]) for x in g) != int(ref[key]):
                    raise ValueError(f"{tag}: {key} mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["verify", "lift", "spawn", "check-lift"])
    parser.add_argument("--variant", type=int, choices=range(3), default=0)
    args = parser.parse_args()
    if not __debug__:
        parser.error("The original checkpoint loader requires assertions")
    with tempfile.TemporaryDirectory(prefix="ippo_transfer_") as tmp:
        work = Path(tmp)
        prepare(work)
        if args.mode == "verify":
            shutil.copyfile(__file__, work / "verify_transfer.py")
            cmd = ["-c", f"import verify_transfer as t; t.verify(t.Path({str(ROOT)!r}))"]
        elif args.mode == "spawn":
            cmd = ["run11_case113.py", "--show"]
        else:
            cmd = ["wait9b_show.py"]
            if args.mode == "lift":
                cmd += ["show", str(args.variant)]
        subprocess.run([sys.executable, "-E", "-B", *cmd], cwd=work, check=True)


if __name__ == "__main__":
    main()
