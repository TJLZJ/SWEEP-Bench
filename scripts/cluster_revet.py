"""Finish upstream-required geometry checks without silently shrinking its catalog."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ["XDG_CACHE_HOME"]) / "sweep_bench/gso/gso_manifest.json"
OUTPUT = Path("/shared/public") / os.environ["USER"] / "SWEEP-Bench/environment/revet-v2"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(ASSETS.read_text())
    published_path = ROOT / "data/vetted_objects.json"
    published = json.loads(published_path.read_text())
    old_pass = {row["id"] for row in published["entries"] if row["verdict"] == "pass"}
    ids = sorted(set(manifest.get("pending_revet", [])) | {
        row["id"] for row in manifest["entries"] if "split_part" in row.get("tags", []) and row["id"] in old_pass
    })
    (OUTPUT / "ids.json").write_text(json.dumps(ids, indent=2))
    (OUTPUT / "published-before.json").write_text(json.dumps(published, indent=2))
    if ids:
        subprocess.run([sys.executable, "scripts/vet_objects.py", "--sources", "all",
                        "--only", *ids, "--out", str(OUTPUT / "results.json"),
                        "--results", str(OUTPUT / "results.jsonl"), "--resume"], check=True)
        result = json.loads((OUTPUT / "results.json").read_text())
        changed = [row for row in result["entries"]
                   if (row["verdict"] == "pass") != (row["id"] in old_pass)]
        (OUTPUT / "changed-verdicts.json").write_text(json.dumps(changed, indent=2))
        assert not changed, "Re-vetting changed published pass membership; inspect before modifying benchmark catalog."
        subprocess.run([sys.executable, "scripts/merge_vetted_results.py", "--from",
                        str(OUTPUT / "results.json"), "--apply"], check=True)
    subprocess.run([sys.executable, "scripts/merge_mesh_manifests.py", "--check-only"], check=True)


if __name__ == "__main__":
    main()
