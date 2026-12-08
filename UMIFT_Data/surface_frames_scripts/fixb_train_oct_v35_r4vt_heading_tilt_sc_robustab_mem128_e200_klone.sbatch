#!/bin/bash
#SBATCH --job-name=fixb-r4vt-heading-robustab
#SBATCH --account=gpu-l40s-weirdlab
#SBATCH --partition=gpu-l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=96:00:00
#SBATCH --chdir=/gscratch/scrubbed/vtevy
#SBATCH --output=/gscratch/scrubbed/vtevy/logs/fixb/%j.out
#SBATCH --error=/gscratch/scrubbed/vtevy/logs/fixb/%j.err

# Heading-tilt r4vt, 8 action dims, 200 epochs. Same seed and exclusions as the sc run.
# a and b use the robust pickle (1st/99th percentiles). sin ψ and cos ψ stay identity.
# The e93b8756 pickle is not used. This script does not start the robot.
# Checkpoints at epochs 0,5,10,15,20,25,30,35,40, then 60,80,100,120,140,160,180, and the last (199).
# topk.k=2 keeps the two lowest val_loss files. latest.ckpt is still overwritten.
# Resubmit of 43454035. That job was OUT_OF_MEMORY at 8 CPUs and 64G. This file is 8 CPUs and 128G.
# Episodes 35 and 44 stay excluded. Field-jump ΔR masking is off.
# Do not point UMIFT_HOST at UMI-FT-surface_frames, UMI-FT-fixb, or UMI-FT-frame_continuity.
# Not submitted. The user submits this.
#
# From geodude, after an interactive Hyak login. Do not run from this file.
# The new zarr hardlinks the causal-foot chunks. rsync sends the file bytes.
#   rsync -a -e "ssh -o ControlMaster=auto -o ControlPersist=8h" \
#     /home/boeing/umi_ft_ws/worktrees/UMI-FT-causal_foot/ \
#     vtevy@klone.hyak.uw.edu:/gscratch/scrubbed/vtevy/UMI-FT-causal_foot/
#   rsync -a -e "ssh -o ControlMaster=auto -o ControlPersist=8h" \
#     /mnt/data/umidata/ft/mold_aware_datasets/stringer_v3.5_fixb_odom_corr/r4vt_heading_tilt \
#     /mnt/data/umidata/ft/mold_aware_datasets/stringer_v3.5_fixb_odom_corr/shared \
#     vtevy@klone.hyak.uw.edu:/gscratch/scrubbed/vtevy/umidata/mold_aware_datasets/stringer_v3.5_fixb_odom_corr/
#   sbatch /gscratch/scrubbed/vtevy/UMI-FT-causal_foot/UMIFT_Data/surface_frames_scripts/fixb_train_oct_v35_r4vt_heading_tilt_sc_robustab_e200_klone.sbatch

set -euo pipefail

SIF="${SIF:-/gscratch/weirdlab/vtevy/images/umift-train_v3.sif}"
UMIFT_HOST="${UMIFT_HOST:-/gscratch/scrubbed/vtevy/UMI-FT-causal_foot}"
DATA_ROOT="${DATA_ROOT:-/gscratch/scrubbed/vtevy/umidata/mold_aware_datasets/stringer_v3.5_fixb_odom_corr}"
CKPT_HOST="${CKPT_HOST:-/gscratch/scrubbed/vtevy/training_outputs/oct_v35_h4s_r4vt_heading_tilt_sc_robustab_mem128}"
WANDB_ENV="${WANDB_ENV:-/gscratch/weirdlab/vtevy/wandb.env}"
SCRIPTS="/opt/umift/UMIFT_Data/surface_frames_scripts"
NORM_FILE="oct_v35_h4s_r4vt_action_normalizer_minmax_heading_tilt_swing_sc_robust_ab.pkl"
NORM_SHA="3f9b16b1b06e4e2c27cba06053da3152c5f12322b35cd5cb94ff744f478d1c41"
RUN_TITLE="oct-v35-h4s-r4vt-heading-tilt_sc_robustab_e200_bs64_valtopk_${SLURM_JOB_ID}"

test -f "${SIF}"
test -f "${UMIFT_HOST}/UMIFT_Data/surface_frames_scripts/fixb_heading_tilt_dataset.py"
test -f "${UMIFT_HOST}/UMIFT_Data/surface_frames_scripts/heading_tilt.py"
test -f "${UMIFT_HOST}/UMIFT_Data/surface_frames_scripts/config/task/umift_oct_fixb_r4vt_heading_tilt_sc_robustab.yaml"
test -f "${UMIFT_HOST}/UMIFT_Data/surface_frames_scripts/assets/normalizers/${NORM_FILE}"
test -d "${DATA_ROOT}/r4vt_heading_tilt/acp_replay_buffer.zarr"
test -f "${DATA_ROOT}/shared/fixb_smooth_frames.npz"
test -f "${DATA_ROOT}/shared/long_dt_gt_100ms.npz"
test "${NORM_SHA}" != "PENDING"

mkdir -p "${CKPT_HOST}" /gscratch/scrubbed/vtevy/logs/fixb

module load apptainer

apptainer exec --nv "${SIF}" python -c \
  'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'

APPTAINER_ARGS=(
  --nv
  --pwd /opt/umift/PyriteML
  --bind "${UMIFT_HOST}:/opt/umift"
  --bind "${DATA_ROOT}:/data"
  --bind "${CKPT_HOST}:/checkpoints"
  --env UMIFT_ROOT=/opt/umift
  --env PYRITE_DATASET_FOLDERS=/data
  --env PYRITE_CHECKPOINT_FOLDERS=/checkpoints
  --env PYTHONPATH="${SCRIPTS}:/opt/umift:/opt/umift/PyriteConfig:/opt/umift/PyriteUtility:/opt/umift/PyriteML"
  --env HYDRA_FULL_ERROR=1
)

if [[ -f "${WANDB_ENV}" ]]; then
  APPTAINER_ARGS+=(--env-file "${WANDB_ENV}")
else
  echo "WARNING: ${WANDB_ENV} not found; wandb may be offline."
fi

apptainer exec "${APPTAINER_ARGS[@]}" "${SIF}" \
  accelerate launch --mixed_precision=bf16 --num-processes=1 \
    /opt/umift/PyriteML/train.py --config-name=train_umift_workspace \
    "hydra.searchpath=[file://${SCRIPTS}/config]" \
    task=umift_oct_fixb_r4vt_heading_tilt_sc_robustab \
    task.dataset_path=/data/r4vt_heading_tilt/acp_replay_buffer.zarr \
    "task.dataset.action_normalizer_path=${SCRIPTS}/assets/normalizers/${NORM_FILE}" \
    task.dataset.action_normalizer_sha256="${NORM_SHA}" \
    task.dataset.reduced_r4=false \
    task.dataset.mask_delta_R_after_field_jumps=false \
    task.dataset.long_dt_mask_path=/data/shared/long_dt_gt_100ms.npz \
    "task.dataset.exclusion_stats_path=/checkpoints/${RUN_TITLE}/exclusion_stats.json" \
    task.dataset.pose_jump_flag_path=null \
    "task.dataset.exclude_episodes=[35,44]" \
    dataloader.batch_size=64 \
    dataloader.prefetch_factor=8 \
    dataloader.num_workers=4 \
    val_dataloader.batch_size=64 \
    val_dataloader.num_workers=4 \
    val_dataloader.shuffle=True \
    training.num_epochs=200 \
    'training.val_at=[0,5,10,15,20,25,30,35,40,60,80,100,120,140,160,180,199]' \
    'training.checkpoint_at=[0,5,10,15,20,25,30,35,40,60,80,100,120,140,160,180,199]' \
    training.log_gradient_norm=true \
    training.log_per_dim_action_loss=true \
    checkpoint.topk.monitor_key=val_loss \
    checkpoint.topk.mode=min \
    checkpoint.topk.k=2 \
    'checkpoint.topk.format_str="epoch={epoch:04d}-val_loss={val_loss:.3f}.ckpt"' \
    checkpoint.save_last_ckpt=true \
    task.drop_depth_inputs=true \
    task.sparse_obs_rgb_down_sample_steps=4 \
    task.sparse_obs_rgb_horizon=16 \
    task.sparse_obs_depth_down_sample_steps=4 \
    task.sparse_obs_depth_horizon=16 \
    task.sparse_obs_low_dim_down_sample_steps=16 \
    task.sparse_obs_low_dim_horizon=51 \
    task.sparse_obs_mold_down_sample_steps=16 \
    task.sparse_obs_mold_horizon=51 \
    task.sparse_obs_wrench_down_sample_steps=1 \
    task.sparse_obs_wrench_horizon=118 \
    task.sparse_action_down_sample_steps=1 \
    task.sparse_action_horizon=64 \
    task.sparse_obs_gripper_down_sample_steps=1 \
    task.sparse_obs_gripper_horizon=1 \
    task.sparse_obs_ultrawide_down_sample_steps=5 \
    task.sparse_obs_ultrawide_horizon=4 \
    logging.name="${RUN_TITLE}" \
    logging.group=oct_v35_h4s_causal_foot \
    "logging.tags=[oct_v35_h4s,r4vt,heading_tilt,heading_tilt_sc,robustab,october_only,exbad,no_depth,l40s,e200,bs64,valtopk]" \
    "hydra.run.dir=/checkpoints/${RUN_TITLE}"
