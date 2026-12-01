"""Final independent readiness audit; fails rather than reporting partial success."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
PUBLIC = Path("/shared/public") / os.environ["USER"] / "SWEEP-Bench"
CACHE = PUBLIC / "assets/cache/sweep_bench/gso"
UPSTREAM = "e88094597d32fc8ff3714fc74b84c5e9d84d34ef"


def read(path):
    return json.loads(Path(path).read_text())


def main():
    assert os.environ.get("SWEEP_ASSET_MAINTENANCE") != "1"
    assert os.environ.get("SWEEP_ALLOW_PARTIAL_OBJECT_CACHE") != "1"
    report = {"upstream": UPSTREAM, "dataset": read(PUBLIC / "dataset-audit.json")}
    assert report["dataset"]["complete"]
    room = PUBLIC / "assets/maniskill/data"
    report["room_assets"] = {name: read(room / f"{name}-provenance.json")
                             for name in ("ycb", "ReplicaCAD", "AI2THOR", "RoboCasa")}
    assert all(item["complete"] for item in report["room_assets"].values())
    for name in ("ycb", "RoboCasa", "AI2THOR"):
        item = report["room_assets"][name]
        sha = hashlib.sha256()
        with Path(item["source_cache"]).open("rb") as stream:
            for block in iter(lambda: stream.read(8*1024*1024), b""):
                sha.update(block)
        assert sha.hexdigest() == item["archive_sha256"], name
        item["sha256_verified"] = True
    replica = report["room_assets"]["ReplicaCAD"]
    inventory = read(PROJECT / ".tmp/replicacad-files.json")
    assert len(inventory) == replica["files"] == 872
    for item in inventory:
        path = Path(replica["target"]) / item["path"]
        assert path.is_file() and path.stat().st_size == item["size"], str(path)
    report["gso_prefetch"] = read(CACHE / "cluster-gso-prefetch.json")
    assert report["gso_prefetch"]["successful"] == report["gso_prefetch"]["total"] == 1033
    report["polyhaven"] = read(CACHE / "cluster-polyhaven-audit.json")
    assert report["polyhaven"]["md5_and_size_verified"] and not report["polyhaven"]["bad"]
    mesh = read(CACHE / "gso_manifest.json")
    assert not mesh["pending_revet"], mesh["pending_revet"]
    original = json.loads(subprocess.check_output(
        ["git", "show", f"{UPSTREAM}:data/vetted_objects.json"], cwd=PROJECT))
    current = read(PROJECT / "data/vetted_objects.json")
    old_pass = {row["id"] for row in original["entries"] if row["verdict"] == "pass"}
    new_pass = {row["id"] for row in current["entries"] if row["verdict"] == "pass"}
    assert old_pass == new_pass, {"removed": sorted(old_pass-new_pass), "added": sorted(new_pass-old_pass)}
    assert not subprocess.check_output(["git", "diff", UPSTREAM, "--", "sweep_bench/tasks"], cwd=PROJECT)
    coverage = subprocess.check_output([sys.executable, "scripts/merge_mesh_manifests.py", "--check-only"],
                                       cwd=PROJECT, text=True)
    report["mesh_catalog"] = {"entries": len(mesh["entries"]), "published_pass": len(old_pass),
                              "pending_revet": 0, "coverage": coverage.strip(), "published_pass_set_unchanged": True}
    report["table_material_check"] = subprocess.check_output(
        [sys.executable, "scripts/fetch_table_materials.py", "--check"], cwd=PROJECT, text=True).strip()
    smoke = read(PUBLIC / "environment/smoke.json")
    assert smoke["total"] == smoke["attempted"] == smoke["passed"] == 83
    assert not smoke["asset_maintenance"] and not smoke["allow_partial_catalog"]
    report["environment_smoke"] = smoke
    visual = read(PUBLIC / "environment/visual-inspection.json")
    assert visual["passed"] and visual["images_inspected"] == 16
    for item in visual["files"]:
        path = PUBLIC / "environment/cases" / item["relative_path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], str(path)
    report["sample_visual_inspection"] = visual
    report["training"] = read(PUBLIC / "act/axle-seat-v1/train_result.json")
    evaluation = read(PUBLIC / "evaluation/axle-seat-v1.json")
    episodes = [ep for result in evaluation["results"].values() for ep in result["episodes"]]
    report["act_evaluation"] = {"episodes": len(episodes), "successes": sum(ep["success"] for ep in episodes),
                                 "protocol": evaluation["protocol"], "details": evaluation}
    report["complete"] = True
    output = PUBLIC / "installation-audit.json"
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({"output": str(output), "complete": True, "tasks": 80,
                      "smoke_passed": smoke["passed"], "published_objects": len(old_pass)}, indent=2))


if __name__ == "__main__":
    main()
