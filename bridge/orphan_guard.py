"""Exit if the supervising process dies (so no orphan keeps the model in RAM).

Active only when SPANISH_SUPERVISOR_PID is set (i.e. when started by supervisor.py).
"""
from __future__ import annotations

import os
import threading
import time


def start_orphan_guard(interval: float = 1.0) -> None:
    pid = os.environ.get("SPANISH_SUPERVISOR_PID")
    if not pid or getattr(start_orphan_guard, "_started", False):
        return
    start_orphan_guard._started = True
    sup = int(pid)

    def watch() -> None:
        while True:
            time.sleep(interval)
            try:
                os.kill(sup, 0)           # signal 0 = existence check
            except ProcessLookupError:
                os._exit(0)
            except PermissionError:
                pass

    threading.Thread(target=watch, name="orphan-guard", daemon=True).start()
