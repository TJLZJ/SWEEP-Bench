"""Run the unchanged importer with the pinned Fuel inventory from prefetch.

Only the listing transport is replaced; version, raw asset contents, mesh
processing, default collision method and manifest logic remain upstream.
"""
import json
import import_objects
from sweep_bench.assets.mesh_import import default_cache_dir


def cached_models(limit, offset, page_size=100):
    path = default_cache_dir() / "cluster-fuel-inventory.json"
    models = json.loads(path.read_text())
    return models[offset:offset + limit]


if __name__ == "__main__":
    import_objects.list_models = cached_models
    import_objects.main()
