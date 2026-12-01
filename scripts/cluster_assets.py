"""Fetch official room/YCB assets via the cluster HF cache, then expose/extract them.

Replaces ManiSkill's direct/local-dir downloads with the cluster-required cache workflow.
Original asset content and expected ManiSkill directory layout are preserved.
"""
import concurrent.futures
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ROOT = Path(os.environ["MS_ASSET_DIR"]) / "data"
SPECS = [
    ("ycb", "haosulab/ManiSkill2", "a1988e0918a9a1f2a9cb46ad7984efc3d422ac63", "data/mani_skill2_ycb.zip", "assets/mani_skill2_ycb"),
    ("ReplicaCAD", "haosulab/ReplicaCAD", "88bdca74dd4ec1f8c994904f7985392fc3f2b4c4", None, "scene_datasets/replica_cad_dataset"),
    ("AI2THOR", "haosulab/AI2THOR", "1a173d5de042aaad8f1af09d4d2bc2ce4004b28a", "ai2thor.zip", "scene_datasets/ai2thor"),
    ("RoboCasa", "haosulab/RoboCasa", "8765d4ada3eb7a95a1544044dbdd572a050fefb8", "robocasa_dataset.zip", "scene_datasets/robocasa_dataset"),
]
ARCHIVE_SHA256 = {
    "ycb": "1551724fd1ac7bad9807ebcf46dd4a788caed5c9499c1225b9bfa080ffbefcb3",
    "AI2THOR": "af97ee255a1a279b33b2bb67f0199f0011a7dab26b3cda1d59dc5dc37ce7db88",
    "RoboCasa": "96a0f9d7c3ee0b0cfc7b69794915094dad87845518d134baf2d580df6bca3835",
}


def fetch(spec):
    name, repo, revision, filename, target = spec
    target = ROOT / target
    report = ROOT / f"{name}-provenance.json"
    if report.exists() and json.loads(report.read_text()).get("complete"):
        print(f"{name}: previously complete", flush=True)
        return
    for attempt in range(4):
        try:
            if filename:
                source = Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision))
            else:
                source = Path(snapshot_download(repo, repo_type="dataset", revision=revision, max_workers=4))
                # snapshot_download 1.10.2 returned successfully after transient
                # mirror errors with only 598/872 links. Verify against pinned
                # upstream metadata independently before declaring completion.
                expected = HfApi().dataset_info(repo, revision=revision, files_metadata=True).siblings
                for item in expected:
                    path = source / item.rfilename
                    if not path.is_file() or path.stat().st_size != item.size:
                        hf_hub_download(repo, item.rfilename, repo_type="dataset", revision=revision)
                missing = [item.rfilename for item in expected
                           if not (source/item.rfilename).is_file()
                           or (source/item.rfilename).stat().st_size != item.size]
                assert not missing, missing
            break
        except Exception:
            if attempt == 3: raise
            time.sleep(5)
    target.mkdir(parents=True, exist_ok=True)
    count = 0
    if filename:
        sha = hashlib.sha256()
        with source.open("rb") as f:
            for block in iter(lambda: f.read(8*1024*1024),b""):sha.update(block)
        assert sha.hexdigest() == ARCHIVE_SHA256[name], (name, sha.hexdigest())
        with zipfile.ZipFile(source) as archive:
            members = [i for i in archive.infolist() if not i.is_dir()]
            roots = {i.filename.split("/")[0] for i in members}
            strip = len(roots)==1 and all("/" in i.filename for i in members)
            for member in members:
                relative = member.filename.split("/",1)[1] if strip else member.filename
                out = target / relative
                assert out.resolve().is_relative_to(target.resolve()), relative
                if not out.exists() or out.stat().st_size != member.file_size:
                    out.parent.mkdir(parents=True,exist_ok=True)
                    with archive.open(member) as src, out.open("wb") as dst:
                        import shutil
                        shutil.copyfileobj(src,dst,8*1024*1024)
                count += 1
    else:
        for item in source.rglob("*"):
            if item.is_file():
                out = target / item.relative_to(source)
                out.parent.mkdir(parents=True,exist_ok=True)
                if not out.exists():os.link(item.resolve(),out)
                assert out.stat().st_size == item.stat().st_size
                count += 1
    report.write_text(json.dumps({"asset":name,"repo":repo,"revision":revision,"filename":filename,
        "source_cache":str(source),"target":str(target),"files":count,"complete":True,
        "archive_sha256": ARCHIVE_SHA256.get(name)},indent=2))
    print(f"{name}: complete, {count} files",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset", choices=[spec[0] for spec in SPECS])
    args = parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch,[spec for spec in SPECS if args.asset is None or spec[0] == args.asset]))
