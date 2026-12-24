from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
HPC_ROOT = "/share/home/hjf/PI_ClosedLoop_HPC/TOP1_PPO"
HPC_S4B = f"{HPC_ROOT}/stage4b_cooling_v3_dt05"
DATA_PATH = f"{HPC_ROOT}/cool_ckpt_3200000.data"

HEADER = f"""# TOP1_PPO Stage 4b v3 resume (800 K tail -> 250 K, dt = 0.5 fs)
# Resumed from portable write_data export of Ubuntu cool_ckpt.b (step 3200000)
units           real
atom_style      full
boundary        p p p
pair_style      lj/class2/coul/long 10.0
pair_modify     mix sixthpower tail yes
bond_style      class2
angle_style     class2
dihedral_style  class2
improper_style  class2
special_bonds   lj/coul 0.0 0.0 1.0

read_data       {DATA_PATH}
kspace_style    pppm 1.0e-4
neighbor        2.0 bin
neigh_modify    every 1 delay 0 check yes one 4000 page 40000
timestep        0.5
reset_timestep  3200000

thermo_style    custom step time temp press density vol pe evdwl epair etotal lx
thermo          10000
thermo_modify   flush yes

variable        myT equal temp
variable        myP equal press
variable        myRho equal density
variable        myVsp equal 1.0/density
variable        myPE equal pe
variable        myLx equal lx
variable        myEvdw equal evdwl
variable        myEpair equal epair
"""

# Dry-run: run 0 + 1 ps (2000 steps) at 800 K
dryrun_text = (
    HEADER
    + """
thermo          500
print "=== TOP1_PPO HPC DRYRUN START ==="
run             0
fix             fdry all npt temp 800.0 800.0 100.0 iso 1.0 1.0 1000.0 drag 0.2
run             2000
unfix           fdry
print "=== TOP1_PPO HPC DRYRUN COMPLETE ==="
"""
)

# Production: restart every 400000 steps (200 ps), finish 800 K tail (20 ps = 40000 steps),
# then 775 K -> 250 K (dT = 25 K, ramp = 30 ps = 60000 steps).
# >= 500 K: 100 ps eq (200000) + 200 ps sample (400000, ave/time every 1000 = 0.5 ps)
# <  500 K:  40 ps eq ( 80000) + 100 ps sample (200000, ave/time every 1000 = 0.5 ps)
parts = [
    HEADER,
    f"restart         400000 {HPC_S4B}/cool_ckpt_dt05.a {HPC_S4B}/cool_ckpt_dt05.b\n",
    """
# Brief 20 ps tail equilibration at 800 K to align seamlessly with 800->775 K ramp
print "=== RESUME TAIL T = 800 K (20 ps) ==="
fix             f800 all npt temp 800.0 800.0 100.0 iso 1.0 1.0 1000.0 drag 0.2
run             40000
unfix           f800
""",
]

temps = list(range(775, 225, -25))
assert temps[0] == 775 and temps[-1] == 250 and len(temps) == 22

prev_t = 800
for idx, t in enumerate(temps, start=6):
    if t >= 500:
        eq_ps, samp_ps = 100, 200
    else:
        eq_ps, samp_ps = 40, 100
    eq_steps = eq_ps * 2000
    samp_steps = samp_ps * 2000
    c_val = t - 273.15
    parts.append(
        f"""
# === Plateau {idx:02d}/27: T = {t} K ({c_val:.2f} C) [{eq_ps}+{samp_ps} ps, dt=0.5 fs] ===
print "=== COOLING PLATEAU T = {t} K ==="
fix             fc_ramp all npt temp {prev_t:.1f} {t:.1f} 100.0 iso 1.0 1.0 1000.0 drag 0.2
run             60000
unfix           fc_ramp
fix             fc_eq all npt temp {t:.1f} {t:.1f} 100.0 iso 1.0 1.0 1000.0 drag 0.2
run             {eq_steps}
fix             fsamp all ave/time 1 1 1000 v_myT v_myP v_myRho v_myVsp v_myPE v_myLx v_myEvdw v_myEpair file {HPC_S4B}/sample_T{t:04d}K.dat
run             {samp_steps}
unfix           fsamp
unfix           fc_eq
"""
    )
    if t == 300:
        parts.append(f"write_restart   {HPC_S4B}/cooled_300K.restart\n")
    prev_t = t

parts.append(
    f"""
write_restart   {HPC_S4B}/cooled_250K.restart
write_data      {HPC_S4B}/cooled_250K.data nocoeff
print "=== STAGE 4B V3 DT05 COMPLETE ==="
"""
)

prod_text = "".join(parts)

dryrun_slurm = f"""#!/bin/bash
#SBATCH -J top1_dry
#SBATCH -p gpu
#SBATCH -w compute-0-0
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:1
#SBATCH -o {HPC_ROOT}/dryrun_slurm_%j.out
#SBATCH -e {HPC_ROOT}/dryrun_slurm_%j.err

set -eo pipefail
echo "HOST=$(hostname) DATE=$(date)"
nvidia-smi --query-gpu=name,index,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
echo "CUDA_VISIBLE_DEVICES=${{CUDA_VISIBLE_DEVICES:-unset}}"

module purge 2>/dev/null || true
module load lammps23802n
export OMP_NUM_THREADS=1
which lmp mpirun

cd {HPC_S4B}
mpirun -np 4 lmp -sf gpu -pk gpu 1 binsize 6.0 -in {HPC_ROOT}/in.stage4b_dryrun_dt05.hpc -log {HPC_S4B}/log.dryrun_dt05
echo "=== TOP1 DRYRUN DONE $(date) ==="
"""

prod_slurm = f"""#!/bin/bash
#SBATCH -J top1_s4b
#SBATCH -p gpu
#SBATCH -w compute-0-0
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --gres=gpu:1
#SBATCH -o {HPC_ROOT}/prod_slurm_%j.out
#SBATCH -e {HPC_ROOT}/prod_slurm_%j.err

set -eo pipefail
echo "[$(date '+%Y-%m-%d %H:%M:%S')] === START TOP1_PPO Stage4B v3 Resume (dt=0.5 fs, 800->250 K) on $(hostname) ==="
nvidia-smi --query-gpu=name,index,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
echo "CUDA_VISIBLE_DEVICES=${{CUDA_VISIBLE_DEVICES:-unset}}"

module purge 2>/dev/null || true
module load lammps23802n
export OMP_NUM_THREADS=1
which lmp mpirun

cd {HPC_S4B}
mpirun -np 4 lmp -sf gpu -pk gpu 1 binsize 6.0 -in {HPC_ROOT}/in.stage4b_resume_dt05.hpc -log {HPC_S4B}/log.stage4b_cooling_pcff_dt05
echo "[$(date '+%Y-%m-%d %H:%M:%S')] === ALL DONE (TOP1_PPO) ==="
"""

files = {
    "in.stage4b_dryrun_dt05.hpc": dryrun_text,
    "in.stage4b_resume_dt05.hpc": prod_text,
    "dryrun_top1.slurm": dryrun_slurm,
    "prod_top1.slurm": prod_slurm,
}
for name, content in files.items():
    p = BASE_DIR / name
    p.write_text(content, encoding="utf-8", newline="\n")
    print(f"Wrote {p.name} ({p.stat().st_size} bytes)")
