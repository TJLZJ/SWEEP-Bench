"""Parallelize only upstream GSO download/extraction; preserve the serial importer.

Each worker owns a different model directory. No mesh manifest, geometry or
collision settings are changed here. The upstream importer subsequently resumes
from these exact raw files and remains the sole manifest writer.
"""
import concurrent.futures
import json
import logging
from pathlib import Path

from import_objects import download_model, find_obj, is_cc_by_4, list_models, resolve_version
import import_objects
from cluster_http import curl_get
from sweep_bench.assets.mesh_import import default_cache_dir


def main():
    import_objects._http_get = lambda url, timeout=60.0, retries=3: curl_get(
        url, timeout, retries, allowed_hosts=("fuel.gazebosim.org",))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = default_cache_dir()
    inventory = root / "cluster-fuel-inventory.json"
    if inventory.exists():
        models = json.loads(inventory.read_text())
    else:
        models = list_models(1100, 0)
        root.mkdir(parents=True, exist_ok=True)
        inventory.write_text(json.dumps(models, indent=2))
    models = [m for m in models if is_cc_by_4(m)]
    errors = []

    def fetch(model):
        name = str(model["name"])
        try:
            model["version"] = resolve_version(model)
            path = find_obj(root / "raw" / name)
            if path is None:
                path = download_model(name, model["version"], root / "raw")
            return {"name": name, "path": str(path), "complete": True}
        except Exception as exc:
            return {"name": name, "complete": False, "error": str(exc)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fetch, model) for model in models]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            result = future.result()
            if not result["complete"]:
                errors.append(result)
            if index % 10 == 0 or not result["complete"]:
                inventory.with_suffix(".pending.json").write_text(json.dumps(models, indent=2))
                inventory.with_suffix(".pending.json").replace(inventory)
                print(f"GSO prefetch {index}/{len(models)}, failures={len(errors)}: {result['name']}", flush=True)
    inventory.write_text(json.dumps(models, indent=2))
    (root / "cluster-gso-prefetch.json").write_text(json.dumps({
        "total": len(models), "successful": len(models) - len(errors), "errors": errors,
        "source": "https://fuel.gazebosim.org/1.0/GoogleResearch", "workers": 4,
    }, indent=2))
    print("GSO prefetch finished; the official importer retries transient failures.", flush=True)


if __name__ == "__main__":
    main()
