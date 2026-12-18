#!/bin/bash
# Fisher matrices at the three SNR=50 injections (mass ratios 1e-3, 1e-4, 1e-5), one array task each.
# lisatools.sif is compiled for sm_80 architecture only
#SBATCH --job-name=fisher_snr50
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="TeslaA100|TeslaA100_80"
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --output=out/%x_%A_%a.out

set -euo pipefail

LISA_DIR=/home/ucl/cp3/bdepoort/LISA
PE_DIR=$LISA_DIR/Few_1PAT1R_Scripts/PE_runs
SIF=$LISA_DIR/lisatools.sif

CONFIGS=(
    config/test_inj_1PA_rec_1PA_eps3_Ollie.yaml
    config/test_inj_1PA_rec_1PA_eps4_Ollie.yaml
    config/config_inj_1PA_rec_1PA_eps_e-5.yaml
)
CONFIG=${CONFIGS[$SLURM_ARRAY_TASK_ID]}

nvidia-smi
cd "$PE_DIR"
echo "Config: $CONFIG"

# binding LISA_DIR serves the live StableEMRIFisher checkout, not the copy in the image
apptainer exec --nv -B "$LISA_DIR" "$SIF" python fisher_snr50.py --config "$CONFIG"
