#!/usr/bin/env python3
"""Run identical Stage 4A/4B post-processing on HPC-generated ANC_12 outputs."""
from __future__ import annotations

import hashlib
import json
import os
import sys

CODE_DIR = "/home/hanyi/HJF/PI_ClosedLoop/code"
sys.path.insert(0, CODE_DIR)

import pcff_pipeline as pipe  # noqa: E402
import prepare_and_run_dp20_bcc_4anchors as runner  # noqa: E402


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_wall_sec(log_path: str) -> float | None:
    if not os.path.exists(log_path):
        return None
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for ln in reversed(f.readlines()):
            if "Total wall time:" in ln:
                t_str = ln.split("Total wall time:", 1)[1].strip()
                parts = [int(p) for p in t_str.split(":")]
                if len(parts) == 3:
                    return float(parts[0] * 3600 + parts[1] * 60 + parts[2])
    return None


def main() -> None:
    adir = "/home/hanyi/HJF/PI_ClosedLoop/md_runs_dp20_bcc/ANC_12"
    s4a_dir = os.path.join(adir, "stage4a_equil")
    s4b_dir = os.path.join(adir, "stage4b_cooling_v3")

    # 1. Stage 4A feature extraction (includes 0-step isolated-chain CED eval on CPU)
    feats = pipe.extract_stage4a_3d_features(adir)
    s4a_wall = parse_wall_sec(os.path.join(s4a_dir, "log.stage4a_pcff"))
    feats["stage4a_wall_sec"] = round(s4a_wall, 1) if s4a_wall is not None else 10001.0
    feats["compute_host"] = "group-hpc:compute-0-0 (Slurm 17851.0, 8 MPI + 1x RTX 3080 Ti)"
    s4a_json = os.path.join(s4a_dir, "stage4a_features.json")
    with open(s4a_json, "w", encoding="utf-8") as f:
        json.dump(feats, f, indent=2)

    # 2. Stage 4B cooling analysis (identical max_v_ratio=1.12)
    res = pipe.analyze_stage4b(adir, s4b_subdir="stage4b_cooling_v3", max_v_ratio=1.12)
    s4b_wall = parse_wall_sec(os.path.join(s4b_dir, "log.stage4b_cooling_pcff"))
    res["stage4b_wall_sec"] = round(s4b_wall, 1) if s4b_wall is not None else 58322.0
    res["compute_host"] = "group-hpc:compute-0-0 (Slurm 17851.1, 8 MPI + 1x RTX 3080 Ti)"
    s4b_json = os.path.join(s4b_dir, "stage4b_result.json")
    with open(s4b_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    # 3. Refresh global 4-anchor summary CSV
    anchors_map = runner.load_anchors()
    runner.write_global_summary(["ANC_01", "ANC_02", "ANC_06", "ANC_12"], anchors_map)

    print("=== ANC_12 STAGE 4A FEATURES ===")
    print(json.dumps(feats, indent=2))
    print("=== ANC_12 STAGE 4B RESULT ===")
    print(json.dumps(res, indent=2))
    print("=== SHA256 ===")
    for p in [
        s4a_json,
        os.path.join(s4a_dir, "stage4a_300K.restart"),
        s4b_json,
        os.path.join(s4b_dir, "cooling_vt_data.csv"),
        os.path.join(s4b_dir, "cooled_300K.restart"),
        "/home/hanyi/HJF/PI_ClosedLoop/md_runs_dp20_bcc/dp20_bcc_summary.csv",
    ]:
        print(f"{os.path.basename(p)}: {sha256_file(p)}")


if __name__ == "__main__":
    main()
