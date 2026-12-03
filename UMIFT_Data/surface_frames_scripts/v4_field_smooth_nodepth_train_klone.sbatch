#!/bin/bash
#SBATCH --job-name=v4-smooth-nodepth
#SBATCH --account=cse
#SBATCH --partition=gpu-l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --constraint=l40|l40s|a40|a100
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --chdir=/gscratch/scrubbed/vtevy
#SBATCH --output=/gscratch/scrubbed/vtevy/logs/v4_field_smooth_nodepth/%j.out
#SBATCH --error=/gscratch/scrubbed/vtevy/logs/v4_field_smooth_nodepth/%j.err

# v4_field_smooth with drop_depth_inputs. Reuses the existing ffsA zarr and
# the causal follow npz. Depth arrays stay in the zarr and are not read.
# topk k=2 plus latest.ckpt. Do not submit until this checkout is on Hyak.

set -euo pipefail

SIF="${SIF:-/gscratch/weirdlab/rzghosh/layup/images/umift-train_v8.sif}"
UMIFT_HOST="${UMIFT_HOST:-/gscratch/scrubbed/vtevy/UMI-FT-v4_nodepth}"
DATA_HOST="${DATA_HOST:-/gscratch/scrubbed/vtevy/umidata/stringer_v4_ffsA_reviewed}"
CKPT_HOST="${CKPT_HOST:-/gscratch/scrubbed/vtevy/training_outputs/v4_field_smooth_nodepth}"
WANDB_ENV="${WANDB_ENV:-/gscratch/weirdlab/vtevy/wandb.env}"

test -f "${SIF}"
test -f "${UMIFT_HOST}/PyriteML/diffusion_policy/config/task/umift_ss_v2_no_scan_v4_field_smooth_nodepth.yaml"
test -d "${DATA_HOST}/acp_replay_buffer.zarr"
test -f "${DATA_HOST}/v4_follow_frames_smooth.npz"
mkdir -p "${CKPT_HOST}" /gscratch/scrubbed/vtevy/logs/v4_field_smooth_nodepth

module load apptainer

apptainer exec --nv "${SIF}" python -c \
  'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'

APPTAINER_ARGS=(
  --nv
  --pwd /opt/umift/PyriteML
  --bind "${UMIFT_HOST}:/opt/umift"
  --bind "${DATA_HOST}:/data"
  --bind "${CKPT_HOST}:/checkpoints"
  --env UMIFT_ROOT=/opt/umift
  --env PYRITE_DATASET_FOLDERS=/data
  --env PYRITE_CHECKPOINT_FOLDERS=/checkpoints
  --env HYDRA_FULL_ERROR=1
)

if [[ -f "${WANDB_ENV}" ]]; then
  APPTAINER_ARGS+=(--env-file "${WANDB_ENV}")
else
  echo "WARNING: ${WANDB_ENV} not found; wandb may be offline."
fi

apptainer exec "${APPTAINER_ARGS[@]}" "${SIF}" \
  accelerate launch --mixed_precision=bf16 --num_processes=1 \
    /opt/umift/PyriteML/train.py --config-name=train_umift_workspace \
    task=umift_ss_v2_no_scan_v4_field_smooth_nodepth \
    task.dataset.val_ratio=0.05 \
    task.dataset.follow_path=/data/v4_follow_frames_smooth.npz \
    dataloader.batch_size=64 \
    dataloader.prefetch_factor=8 \
    dataloader.num_workers=32 \
    val_dataloader.batch_size=64 \
    val_dataloader.shuffle=true \
    training.num_epochs=200 \
    training.checkpoint_every=5 \
    checkpoint.topk.monitor_key=val_sparse_vt_naction_mse_error \
    checkpoint.topk.k=2 \
    checkpoint.save_last_ckpt=true \
    task.sparse_obs_rgb_down_sample_steps=5 \
    task.sparse_obs_rgb_horizon=10 \
    task.sparse_obs_ultrawide_down_sample_steps=5 \
    task.sparse_obs_ultrawide_horizon=10 \
    task.sparse_obs_depth_down_sample_steps=5 \
    task.sparse_obs_depth_horizon=10 \
    task.sparse_obs_scan_heatmap_down_sample_steps=1 \
    task.sparse_obs_scan_heatmap_horizon=1 \
    task.sparse_obs_low_dim_down_sample_steps=16 \
    task.sparse_obs_low_dim_horizon=50 \
    task.sparse_obs_gripper_down_sample_steps=1 \
    task.sparse_obs_gripper_horizon=1 \
    task.sparse_obs_wrench_down_sample_steps=2 \
    task.sparse_obs_wrench_horizon=64 \
    task.sparse_action_down_sample_steps=1 \
    task.sparse_action_horizon=24 \
    task.dataset_path=/data/acp_replay_buffer.zarr \
    logging.name=v4-field-smooth-nodepth \
    hydra.run.dir=/checkpoints/v4-field-smooth-nodepth
