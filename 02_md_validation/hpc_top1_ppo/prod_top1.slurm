#!/bin/bash
#SBATCH -J top1_s4b
#SBATCH -p gpu
#SBATCH -w compute-0-0
#SBATCH -N 1
#SBATCH -n 8
#SBATCH --gres=gpu:1
#SBATCH -o /share/home/hjf/PI_ClosedLoop_HPC/TOP1_PPO/prod_slurm_%j.out
#SBATCH -e /share/home/hjf/PI_ClosedLoop_HPC/TOP1_PPO/prod_slurm_%j.err

set -eo pipefail
echo "[$(date '+%Y-%m-%d %H:%M:%S')] === START TOP1_PPO Stage4B v3 Resume (dt=0.5 fs, 800->250 K) on $(hostname) ==="
nvidia-smi --query-gpu=name,index,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

module purge 2>/dev/null || true
module load lammps23802n
export OMP_NUM_THREADS=1
which lmp mpirun

cd /share/home/hjf/PI_ClosedLoop_HPC/TOP1_PPO/stage4b_cooling_v3_dt05
mpirun -np 8 lmp -sf gpu -pk gpu 1 binsize 6.0 -in /share/home/hjf/PI_ClosedLoop_HPC/TOP1_PPO/in.stage4b_resume_dt05.hpc -log /share/home/hjf/PI_ClosedLoop_HPC/TOP1_PPO/stage4b_cooling_v3_dt05/log.stage4b_cooling_pcff_dt05
echo "[$(date '+%Y-%m-%d %H:%M:%S')] === ALL DONE (TOP1_PPO) ==="
