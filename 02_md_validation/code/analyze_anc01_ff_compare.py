#!/usr/bin/env python3
"""Compare ANC_01 Stage 4A density & energy across A (PCFF+BI), B (PCFF+BCC), C (GAFF2+BCC)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

SCRATCH_A_LOG = Path(
    r"C:\Users\HJF416\.gemini\antigravity\brain\7bb76ed7-b1aa-4d75-aca1-30b0a1c2c5c0\scratch\dp8_log.stage4a_pcff"
)
FF_DIR = Path(r"e:\paper_reading\PI_ClosedLoop\md_runs\ANC_01_FF_COMPARE")
B_DIR = FF_DIR / "B_pcff_bcc" / "stage4a_equil"
C_DIR = FF_DIR / "C_gaff2_bcc" / "stage4a_equil"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_prod_thermo(path: Path) -> dict[str, np.ndarray]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            vals = [float(x) for x in s.split()]
            rows.append(vals)
    arr = np.asarray(rows, dtype=float)
    # Typical fix ave/time columns: check count carefully
    return {"raw": arr, "n_rows": len(rows), "n_cols": arr.shape[1] if len(rows) else 0}


def parse_stage_thermo(log_path: Path) -> dict[str, dict[str, float]]:
    """Parse average density/T/P/PE/Evdw/Ecoul/Elong for each S4A_xx block (second half of block)."""
    text = log_path.read_text(encoding="utf-8", errors="replace")
    sections = re.split(r"===\s*(S4A_\d+:[^=]+?)\s*===", text)
    out: dict[str, dict[str, float]] = {}
    for i in range(1, len(sections), 2):
        title = sections[i].strip()
        key = title.split(":")[0].strip()
        body = sections[i + 1]
        data_rows = []
        headers = None
        for line in body.splitlines():
            s = line.strip()
            if s.startswith("Step ") and "Density" in s:
                headers = s.split()
                continue
            if headers is not None:
                if s.startswith("Loop time") or s.startswith("ERROR") or s.startswith("WARNING"):
                    headers = None
                    continue
                parts = s.split()
                if len(parts) == len(headers):
                    try:
                        data_rows.append([float(x) for x in parts])
                    except ValueError:
                        pass
        if not data_rows:
            continue
        arr = np.asarray(data_rows, dtype=float)
        # Re-read header from body
        hdr_match = re.search(r"^\s*(Step\s+.*Density.*)$", body, re.MULTILINE)
        if not hdr_match:
            continue
        hdr = hdr_match.group(1).split()
        col = {name: idx for idx, name in enumerate(hdr)}
        half = arr[len(arr) // 2 :]
        stat: dict[str, float] = {
            "title": title,
            "n_pts": float(len(arr)),
            "rho_last": float(arr[-1, col["Density"]]),
            "rho_mean_half": float(np.mean(half[:, col["Density"]])),
            "rho_std_half": float(np.std(half[:, col["Density"]], ddof=1)) if len(half) > 1 else 0.0,
        }
        for name in ["Temp", "Press", "PotEng", "E_vdwl", "E_coul", "E_long", "Lx"]:
            if name in col:
                stat[f"{name}_mean_all"] = float(np.mean(arr[:, col[name]]))
                stat[f"{name}_mean_half"] = float(np.mean(half[:, col[name]]))
        if key == "S4A_14":
            stat["rho_mean_all"] = float(np.mean(arr[:, col["Density"]]))
            stat["rho_std_all"] = float(np.std(arr[:, col["Density"]], ddof=1)) if len(arr) > 1 else 0.0
            bins = np.array_split(arr[:, col["Density"]], 5)
            stat["rho_5bins"] = [round(float(np.mean(b)), 5) for b in bins]
        out[key] = stat
    return out


def parse_warnings_and_danger(log_path: Path) -> dict[str, object]:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    warnings = [l.strip() for l in text.splitlines() if "WARNING" in l]
    errors = [l.strip() for l in text.splitlines() if "ERROR" in l]
    dangers = [int(x) for x in re.findall(r"Dangerous builds\s*=\s*(\d+)", text)]
    return {
        "n_warnings": len(warnings),
        "n_errors": len(errors),
        "max_dangerous": max(dangers) if dangers else 0,
        "warnings": warnings[:10],
        "errors": errors[:10],
    }


def main() -> None:
    groups = [
        ("A_pcff_bi", SCRATCH_A_LOG, None),
        ("B_pcff_bcc", B_DIR / "log.stage4a_pcff_bcc", B_DIR / "prod_300K_thermo.dat"),
        ("C_gaff2_bcc", C_DIR / "log.stage4a_gaff2_bcc", C_DIR / "prod_300K_thermo.dat"),
    ]
    summary = {}
    for name, log_path, prod_path in groups:
        if not log_path.exists():
            print(f"[SKIP] Missing {log_path}")
            continue
        stages = parse_stage_thermo(log_path)
        audit = parse_warnings_and_danger(log_path)
        entry = {
            "log_path": str(log_path),
            "log_sha256": sha256_file(log_path),
            "audit": audit,
            "stages": stages,
        }
        if prod_path is not None and prod_path.exists():
            prod = parse_prod_thermo(prod_path)
            arr = prod["raw"]
            # header comment line
            header_line = ""
            with prod_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("#") and ("Step" in line or "TimeStep" in line):
                        header_line = line.strip()
            entry["prod_path"] = str(prod_path)
            entry["prod_sha256"] = sha256_file(prod_path)
            entry["prod_header"] = header_line
            entry["prod_n_rows"] = prod["n_rows"]
            entry["prod_n_cols"] = prod["n_cols"]
            # Inspect densities assuming typical column layout: print summary
            if prod["n_rows"] > 0:
                entry["prod_col_means"] = [round(float(x), 5) for x in np.mean(arr, axis=0)]
                entry["prod_col_stds"] = [round(float(x), 5) for x in np.std(arr, axis=0, ddof=1)] if len(arr) > 1 else []
        summary[name] = entry

    print("\n=== AUDIT SUMMARY ===")
    for name, e in summary.items():
        a = e["audit"]
        print(f"{name:12s} | warns={a['n_warnings']} errs={a['n_errors']} max_danger={a['max_dangerous']} | log_sha={e['log_sha256'][:12]}...")

    print("\n=== COMPRESSION DENSITY CURVE (second-half mean, g/cm^3) ===")
    keys = ["S4A_06", "S4A_09", "S4A_12", "S4A_14"]
    labels = {
        "S4A_06": "300K 10000atm",
        "S4A_09": "300K  5000atm",
        "S4A_12": "300K  1000atm",
        "S4A_14": "300K     1atm",
    }
    print(f"{'Stage':22s} | {'A_pcff_bi':>16s} | {'B_pcff_bcc':>16s} | {'C_gaff2_bcc':>16s}")
    for k in keys:
        vals = []
        for g in ["A_pcff_bi", "B_pcff_bcc", "C_gaff2_bcc"]:
            st = summary.get(g, {}).get("stages", {}).get(k)
            if st:
                vals.append(f"{st['rho_mean_half']:.4f}±{st['rho_std_half']:.4f}")
            else:
                vals.append("N/A")
        print(f"{k + ' ' + labels[k]:22s} | {vals[0]:>16s} | {vals[1]:>16s} | {vals[2]:>16s}")

    print("\n=== S4A_14 FULL 250ps (all thermo samples) & 5x50ps BINS ===")
    for g in ["A_pcff_bi", "B_pcff_bcc", "C_gaff2_bcc"]:
        st = summary.get(g, {}).get("stages", {}).get("S4A_14")
        if st:
            print(
                f"{g:12s}: mean={st['rho_mean_all']:.5f} ± {st['rho_std_all']:.5f} g/cm³ "
                f"| T={st.get('Temp_mean_all', 0):.2f} K | P={st.get('Press_mean_all', 0):.1f} atm "
                f"| PE={st.get('PotEng_mean_all', 0):.1f} | Evdw={st.get('E_vdwl_mean_all', 0):.1f} "
                f"| Ecoul={st.get('E_coul_mean_all', 0):.1f} | Elong={st.get('E_long_mean_all', 0):.1f}"
            )
            print(f"              5-bin drift: {st['rho_5bins']}")
        if "prod_header" in summary.get(g, {}):
            e = summary[g]
            print(f"              prod_dat ({e['prod_n_rows']} rows): {e['prod_header']}")
            print(f"              prod_means: {e['prod_col_means']}")
            print(f"              prod_stds : {e['prod_col_stds']}")

    out_json = FF_DIR / "ff_compare_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved summary -> {out_json}")


if __name__ == "__main__":
    main()
