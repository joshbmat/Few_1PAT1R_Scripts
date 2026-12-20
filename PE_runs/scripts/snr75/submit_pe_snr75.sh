#!/bin/bash
# PE at SNR=75 for mass ratios 1e-3, 1e-4, 1e-5 (1PA injection), four recoveries each:

#SBATCH --job-name=pe_snr75
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="TeslaA100|TeslaA100_80"
#SBATCH --cpus-per-task=4
#SBATCH --time=20:00:00
#SBATCH --array=0-11
#SBATCH --output=out/%x_%A_%a.out

set -euo pipefail

LISA_DIR=/home/ucl/cp3/bdepoort/LISA
PE_DIR=$LISA_DIR/Few_1PAT1R_Scripts/PE_runs
SIF=$LISA_DIR/lisatools.sif

CONFIGS=(
    config/snr75/snr75_eps3_inj_1PA_rec_1PA.yaml
    config/snr75/snr75_eps3_inj_1PA_rec_0PA.yaml
    config/snr75/snr75_eps3_inj_1PA_rec_1PA_amps.yaml
    config/snr75/snr75_eps3_inj_1PA_rec_1PA_evol.yaml
    config/snr75/snr75_eps4_inj_1PA_rec_1PA.yaml
    config/snr75/snr75_eps4_inj_1PA_rec_0PA.yaml
    config/snr75/snr75_eps4_inj_1PA_rec_1PA_amps.yaml
    config/snr75/snr75_eps4_inj_1PA_rec_1PA_evol.yaml
    config/snr75/snr75_eps5_inj_1PA_rec_1PA.yaml
    config/snr75/snr75_eps5_inj_1PA_rec_0PA.yaml
    config/snr75/snr75_eps5_inj_1PA_rec_1PA_amps.yaml
    config/snr75/snr75_eps5_inj_1PA_rec_1PA_evol.yaml
)
CONFIG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}

# writable FEW / numba storage set in the container's %environment; FEW refuses a missing directory
mkdir -p "$LISA_DIR/few-data" "$LISA_DIR/numba-cache"

nvidia-smi
cd "$PE_DIR"
echo "Config: $CONFIG"

# num_samples in the configs is an upper bound: stop sampling with SIGINT 10 min before the
# walltime, so the HDF5 backend is closed cleanly instead of killed mid-write by SLURM.
# binding LISA_DIR serves the live code checkouts, not the copies in the image
set +e
timeout --signal=INT --kill-after=5m 19h50m \
    apptainer exec --nv -B "$LISA_DIR" "$SIF" python PE_response.py --config "$CONFIG"
status=$?
set -e
if [ "$status" -eq 124 ]; then
    echo "Sampling stopped at the time limit (expected)."
    exit 0
fi
exit "$status"
