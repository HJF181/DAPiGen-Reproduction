#!/usr/bin/env python3
"""Split S4A_01 and S4A_02 pre-compression runs so pppm_gpu refreshes its grid."""
from pathlib import Path
import shutil

ROOT = Path("/home/hanyi/HJF/PI_ClosedLoop/md_runs/ANC_01_FF_COMPARE")
TARGETS = [
    ROOT / "B_pcff_bcc" / "stage4a_equil" / "in.stage4a_pcff_bcc",
    ROOT / "C_gaff2_bcc" / "stage4a_equil" / "in.stage4a_gaff2_bcc",
]

OLD_1 = """fix             f1 all npt temp 900.0 900.0 100.0 iso 20.0 100.0 1000.0 drag 0.2
run             40000
unfix           f1"""

NEW_1 = """# Split into 4x10 ps segments to refresh PPPM GPU grid during 15x volume compression
fix             f1a all npt temp 900.0 900.0 100.0 iso 20.0 40.0 1000.0 drag 0.2
run             10000
unfix           f1a
fix             f1b all npt temp 900.0 900.0 100.0 iso 40.0 60.0 1000.0 drag 0.2
run             10000
unfix           f1b
fix             f1c all npt temp 900.0 900.0 100.0 iso 60.0 80.0 1000.0 drag 0.2
run             10000
unfix           f1c
fix             f1d all npt temp 900.0 900.0 100.0 iso 80.0 100.0 1000.0 drag 0.2
run             10000
unfix           f1d"""

OLD_2 = """fix             f2 all npt temp 900.0 900.0 100.0 iso 100.0 500.0 1000.0 drag 0.2
run             40000
unfix           f2"""

NEW_2 = """# Split into 2x20 ps segments to keep PPPM GPU grid matched to shrinking box
fix             f2a all npt temp 900.0 900.0 100.0 iso 100.0 300.0 1000.0 drag 0.2
run             20000
unfix           f2a
fix             f2b all npt temp 900.0 900.0 100.0 iso 300.0 500.0 1000.0 drag 0.2
run             20000
unfix           f2b"""

for path in TARGETS:
    text = path.read_text(encoding="utf-8")
    backup = path.with_suffix(path.suffix + ".orig")
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"Backed up {path.name} -> {backup.name}")
    if OLD_1 in text and OLD_2 in text:
        updated = text.replace(OLD_1, NEW_1, 1).replace(OLD_2, NEW_2, 1)
        path.write_text(updated, encoding="utf-8")
        print(f"Patched {path}")
    elif "f1a all npt" in text and "f2a all npt" in text:
        print(f"Already patched: {path}")
    else:
        raise RuntimeError(f"Expected S4A_01/S4A_02 block not found in {path}")
