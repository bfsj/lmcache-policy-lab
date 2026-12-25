import ctypes
import os
import threading
import time
from pathlib import Path

_lock = threading.Lock()
_lib = None


def enable(role):
    global _lib
    if _lib is not None:
        return
    with _lock:
        if _lib is not None:
            return
        out = Path(os.environ["MP_TRACE_PATH"])
        lib = ctypes.CDLL(str(out / "activity.so"))
        lib.begin_trace.argtypes = [ctypes.c_char_p]
        start = lib.begin_trace(os.fsencode(out / (role + ".tsv")))
        if start:
            raise RuntimeError((role, start))
        _lib = lib

        def drain():
            for i in range(12000):
                if (out / "flush").is_file():
                    rc = lib.end_trace()
                    (out / (role + ".done")).write_text(f"{os.getpid()} {rc}")
                    return
                time.sleep(0.08)

        threading.Thread(target=drain, daemon=True).start()
