#!/usr/bin/env bash
set -euo pipefail

MPIRUN=/usr/bin/mpirun
LMP=/home/hanyi/HJF/lammps_rtx2070/build/lmp
ROOT=/home/hanyi/HJF/PI_ClosedLoop/md_runs/ANC_01_FF_COMPARE
MODE="${1:-dryrun}"

if [[ "$MODE" == "dryrun" ]]; then
  cat > "$ROOT/work/dryrun_b.in" <<EOF
units real
atom_style full
boundary p p p
pair_style lj/class2/coul/long 10.0
pair_modify mix sixthpower tail yes
bond_style class2
angle_style class2
dihedral_style class2
improper_style class2
special_bonds lj/coul 0.0 0.0 1.0
read_data $ROOT/B_pcff_bcc/step1_topo/ANC_01_pcff_bcc.data
kspace_style pppm 1.0e-4
thermo_style custom step temp press density pe ebond eangle edihed eimp evdwl ecoul elong
run 0
EOF

  cat > "$ROOT/work/dryrun_c.in" <<EOF
units real
atom_style full
boundary p p p
pair_style lj/cut/coul/long 10.0
pair_modify mix arithmetic tail yes
bond_style harmonic
angle_style harmonic
dihedral_style fourier
improper_style cvff
special_bonds lj 0.0 0.0 0.5 coul 0.0 0.0 0.8333333333
read_data $ROOT/C_gaff2_bcc/step1_topo/ANC_01_gaff2_bcc.data
kspace_style pppm 1.0e-4
thermo_style custom step temp press density pe ebond eangle edihed eimp evdwl ecoul elong
run 0
EOF

  echo "=== DRYRUN B: PCFF + AM1-BCC ==="
  "$MPIRUN" -np 4 "$LMP" -sf gpu -pk gpu 1 binsize 6.0 -in "$ROOT/work/dryrun_b.in" -log "$ROOT/work/dryrun_b.log" | grep -E "WARNING|ERROR|Step |^ *0 |atoms|system charge" || true

  echo "=== DRYRUN C: GAFF2 + AM1-BCC ==="
  "$MPIRUN" -np 4 "$LMP" -sf gpu -pk gpu 1 binsize 6.0 -in "$ROOT/work/dryrun_c.in" -log "$ROOT/work/dryrun_c.log" | grep -E "WARNING|ERROR|Step |^ *0 |atoms|system charge" || true
  echo "=== DRYRUN DONE ==="
  exit 0
fi

if [[ "$MODE" == "run" ]]; then
  echo "[$(date '+%F %T')] === START B: PCFF + AM1-BCC Stage 4A ==="
  cd "$ROOT/B_pcff_bcc/stage4a_equil"
  set +e
  "$MPIRUN" -np 4 "$LMP" -sf gpu -pk gpu 1 binsize 6.0 -in in.stage4a_pcff_bcc -log log.stage4a_pcff_bcc > stdout_stage4a.log 2>&1
  RC_B=$?
  set -e
  echo "[$(date '+%F %T')] === DONE B: PCFF + AM1-BCC Stage 4A (rc=$RC_B) ==="

  echo "[$(date '+%F %T')] === START C: GAFF2 + AM1-BCC Stage 4A ==="
  cd "$ROOT/C_gaff2_bcc/stage4a_equil"
  set +e
  "$MPIRUN" -np 4 "$LMP" -sf gpu -pk gpu 1 binsize 6.0 -in in.stage4a_gaff2_bcc -log log.stage4a_gaff2_bcc > stdout_stage4a.log 2>&1
  RC_C=$?
  set -e
  echo "[$(date '+%F %T')] === DONE C: GAFF2 + AM1-BCC Stage 4A (rc=$RC_C) ==="
  echo "[$(date '+%F %T')] === ALL FF COMPARE STAGE 4A DONE (rc_b=$RC_B, rc_c=$RC_C) ==="
  exit 0
fi

echo "Usage: $0 [dryrun|run]" >&2
exit 2
