"""Prefetch the original Poly Haven assets required by the published catalog.

Avoid downloading newly published furniture/terrain assets that the upstream
importer would reject. Every published passing Poly Haven id and split parent
is included; the upstream mesh/physics importer itself is unchanged.
"""
import argparse
import concurrent.futures
import json
import io
from pathlib import Path
import re
import sys
import time

import import_polyhaven as upstream
from split_merged_sets import merged_set_parents
from sweep_bench.assets.mesh_import import default_cache_dir
from cluster_http import curl_get

ROOT = default_cache_dir()
INVENTORY = ROOT / "cluster-polyhaven-inventory.json"
ORIGINAL_API_GET = upstream.api_get
upstream._open = lambda url, timeout: io.BytesIO(curl_get(
    upstream._check_url(url), timeout, allowed_hosts=("polyhaven.com", "polyhaven.org"))[0])


def cached_api(url, timeout=60.0):
    slug = url.rsplit("/", 1)[-1]
    cache = ROOT / "polyhaven-metadata" / f"{slug}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    for attempt in range(5):
        try:
            result = ORIGINAL_API_GET(url, timeout)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(result, indent=2))
            return result
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2*(attempt+1))


def prefetch():
    upstream.api_get = cached_api
    if INVENTORY.exists():
        models = json.loads(INVENTORY.read_text())
    else:
        published = Path(__file__).resolve().parents[1] / "data/vetted_objects.json"
        data = json.loads(published.read_text())
        ids = [e["id"] for e in data["entries"] if e["verdict"] == "pass"]
        ids += merged_set_parents(published)
        required = {re.sub(r"_part\d+$", "", name)
                 for name in ids if name.startswith("polyhaven_")}
        all_models = upstream.list_models()
        names = {upstream.slug_for(name, "polyhaven"): name for name in all_models}
        missing = required - set(names)
        assert not missing, f"Published assets absent from Poly Haven API: {sorted(missing)}"
        slugs = [names[object_id] for object_id in sorted(required)]
        models = {name: all_models[name] for name in slugs}
        ROOT.mkdir(parents=True, exist_ok=True)
        INVENTORY.write_text(json.dumps(models, indent=2))
    upstream.api_get = cached_api

    def fetch(slug):
        for attempt in range(3):
            try:
                path = upstream.download_asset(slug, ROOT / "raw/polyhaven")
                return {"slug": slug, "complete": True, "path": str(path)}
            except Exception as exc:
                if attempt == 2:
                    return {"slug": slug, "complete": False, "error": str(exc)}
                time.sleep(2)

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fetch, name) for name in models]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"Poly Haven {len(results)}/{len(models)}: {result}", flush=True)
    (ROOT / "cluster-polyhaven-prefetch.json").write_text(json.dumps(results, indent=2))
    if not all(r["complete"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    if "--prefetch" in sys.argv:
        prefetch()
    else:
        upstream.list_models = lambda: json.loads(INVENTORY.read_text())
        upstream.api_get = cached_api
        upstream.main()
