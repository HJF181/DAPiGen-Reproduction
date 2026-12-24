#!/usr/bin/env python3
import json

ROOT = "/home/hanyi/HJF/PI_ClosedLoop/md_runs_dp20_bcc"
for aid in ["ANC_01", "ANC_02", "ANC_06", "ANC_12"]:
    p = f"{ROOT}/{aid}/step1_topo/prep_audit.json"
    d = json.load(open(p, encoding="utf-8"))
    print(f"\n=== {aid} ({d['short_name']}) ===")
    print(f"  atoms={d['total_atoms']} ({d['n_chains']}x{d['n_atoms_per_chain']}) | dryrun_ok={d['dryrun_ok']} | warn={len(d['dryrun_warnings'])} | err={len(d['dryrun_errors'])}")
    pa = d["patch_audit"]
    print(f"  unpatched: bonds={pa['unpatched_zero_bonds']} ang={pa['unpatched_zero_angles']} dih={pa['unpatched_zero_dihedrals']} imp={pa['unpatched_zero_sp2_impropers']}")
    bi = d["am1bcc_info"]
    print(f"  sqm_mode: {bi.get('sqm_mode', 'reused_full_opt')}")
    print(f"  dp3->dp20: raw_net={bi['dp20_raw_net_q']:+.6f}, shift={bi['dp20_shift_per_atom']:+.6f}/atom, final_net={bi['dp20_final_net_q']:.2e}")
    print(f"  q_range(dp3): [{bi['dp3_q_min']:+.4f}, {bi['dp3_q_max']:+.4f}]")
    print(f"  sha256(box_bcc): {d['sha256']['box_data_bcc']}")
    print("  BI -> AM1-BCC:")
    for k, v in d["box_charge_replace"]["charge_comp"].items():
        if abs(v["diff"]) >= 0.03 or k in ("o", "o_1", "n_2", "c_1", "f", "c", "cf"):
            print(f"    {k:6s} (n={v['n']:4d}): BI={v['bi_mean']:+.4f} -> BCC={v['bcc_mean']:+.4f} (diff={v['diff']:+.4f})")
