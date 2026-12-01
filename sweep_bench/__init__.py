import importlib
import os
import pkgutil

from sweep_bench import tasks

# Asset maintenance must run before pending_revet objects can serve task catalogs.
# Normal benchmark imports still register every task and enforce full catalogs.
if os.environ.get("SWEEP_ASSET_MAINTENANCE") != "1":
    for _module in pkgutil.iter_modules(tasks.__path__, tasks.__name__ + "."):
        importlib.import_module(_module.name)
