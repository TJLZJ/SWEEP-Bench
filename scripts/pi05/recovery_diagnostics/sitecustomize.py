"""Opt-in diagnostics only: no simulator, numerical library, RNG or policy imports."""
import faulthandler
import json
import os
from pathlib import Path
import signal

_directory = os.environ.get('SWEEP_RECOVERY_DIAGNOSTICS')
if _directory:
    _root = Path(_directory)
    _root.mkdir(parents=True, exist_ok=True)
    _stream = (_root / f'{os.getpid()}.stack.log').open('a', buffering=1)
    faulthandler.enable(file=_stream, all_threads=True)
    faulthandler.register(signal.SIGUSR1, file=_stream, all_threads=True, chain=False)
    # Publish only after the handler is installed; watchdog never signals unregistered PIDs.
    (_root / f'{os.getpid()}.ready.json').write_text(json.dumps({'pid': os.getpid(), 'ppid': os.getppid()}))
