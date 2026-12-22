"""Only replace session offsets, then execute the unmodified paired late driver."""
from pathlib import Path
import runpy
from held import OFFSETS
from session_replay import WINDOWS

if __name__ == "__main__":
    assert WINDOWS=={"A":128,"B":144,"C":160,"D":176}
    WINDOWS.update(OFFSETS)
    runpy.run_path(str(Path(__file__).with_name("late_bench.py")),run_name="__main__")
