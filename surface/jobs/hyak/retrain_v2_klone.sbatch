#!/bin/bash
#SBATCH --job-name=r1rel-v2
#SBATCH --account=weirdlab
#SBATCH --partition=gpu-l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=320G
#SBATCH --time=48:00:00
#SBATCH --chdir=/gscratch/scrubbed/vtevy
#SBATCH --output=/gscratch/scrubbed/vtevy/logs/fixb/%j.out
#SBATCH --error=/gscratch/scrubbed/vtevy/logs/fixb/%j.err

# sbatch retrain_v2_klone.sbatch configs/train/r1rel_local_v2.yaml
# The yaml is the only argument. Horizons match the r1rel_local h4s recipe.
# transfer, rsync from geodude before sbatch (this script does not copy them):
#   dataset_zarr
#   long_dt   -> dirname(dirname(dataset_zarr))/shared/$(basename long_dt)
#     stringer_v4_fixb/shared/episode_filter_v4.npz
#     stringer_v4_fixb/shared/long_dt_gt_100ms_v4.npz is the empty dt-only mask
#   assets/<normalizer> is inside the git archive
#   shared/fixb_field.npz and fixb_smooth_frames.npz are inference, not this job

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: sbatch retrain_v2_klone.sbatch configs/train/<name>.yaml" >&2
  exit 2
fi
YAML=$1
SIF=/gscratch/weirdlab/vtevy/images/umift-train_v3.sif

get() {
  awk -F': ' -v k="$1" '$1 == k { print $2; exit }' "$YAML"
}

COMMIT=$(get commit)
if [[ ! ${COMMIT} =~ ^[0-9a-f]{40}$ ]]; then
  echo "commit is '${COMMIT}'. Set it to the archived retrain hash before sbatch." >&2
  exit 2
fi

CODE=/gscratch/scrubbed/vtevy/UMI-FT-retrain_v2/${COMMIT}
TASK=$(get task)
ZARR=$(get dataset_zarr)
NORM=$(basename "$(get normalizer)")
SHA=$(get normalizer_sha256)
LONG_DT=$(get long_dt)
EPOCHS=$(get epochs)
BATCH=$(get batch_size)
TOPK=$(get topk)
CKPT=$(get checkpoint_dir)
OFFSET_M=$(get lateral_offset_m)
OFFSET_P=$(get lateral_offset_prob)
RUN_NAME=$(get run_name)
LR=$(get lr)
INIT_CKPT=$(get init_ckpt)
WARMUP=$(get warmup_steps)
VAL_RATIO=$(get val_ratio)
MONITOR=$(get monitor)
if [[ -z "${MONITOR}" ]]; then
  MONITOR=val_loss
fi

test -f "${SIF}"
test -d "${CODE}"
test -d "${ZARR}"
test -f "${LONG_DT}"
test -f "${CODE}/surface/datasets/assets/normalizers/${NORM}"
if [[ -n "${INIT_CKPT}" ]]; then
  test -f "${INIT_CKPT}"
fi
mkdir -p "${CKPT}" /gscratch/scrubbed/vtevy/logs/fixb

# Same directory on a resubmit of this commit, so latest.ckpt and wandb resume.
# A new commit is a new directory.
RUN_TITLE="${RUN_NAME}_${COMMIT:0:7}"
SCRIPTS="/opt/umift/surface"

module load apptainer

APPTAINER_ARGS=(
  --nv
  --pwd /opt/umift/PyriteML
  --bind "${CODE}:/opt/umift"
  --bind "$(dirname "$(dirname "${ZARR}")"):/data"
  --bind "${CKPT}:/checkpoints"
  --env UMIFT_ROOT=/opt/umift
  --env PYRITE_DATASET_FOLDERS=/data
  --env PYRITE_CHECKPOINT_FOLDERS=/checkpoints
  --env PYTHONPATH="${SCRIPTS}:/opt/umift:/opt/umift/PyriteConfig:/opt/umift/PyriteUtility:/opt/umift/PyriteML"
  --env HYDRA_FULL_ERROR=1
)
WANDB_ENV=/gscratch/weirdlab/vtevy/wandb.env
if [[ -f "${WANDB_ENV}" ]]; then
  APPTAINER_ARGS+=(--env-file "${WANDB_ENV}")
fi

# dataset_zarr is .../stringer_v3.5_fixb_odom_corr/<name>/acp_replay_buffer.zarr
REL_ZARR=/data/$(basename "$(dirname "${ZARR}")")/acp_replay_buffer.zarr
REL_LONG=/data/shared/$(basename "${LONG_DT}")

EXTRA=()
if [[ -n "${LR}" ]]; then
  EXTRA+=("optimizer.lr=${LR}")
fi
if [[ -n "${INIT_CKPT}" ]]; then
  # Apptainer only sees the code, dataset, and checkpoint binds. A host
  # /gscratch path is missing inside the container. Mount the file read-only.
  INIT_DIR=$(dirname "${INIT_CKPT}")
  INIT_BASE=$(basename "${INIT_CKPT}")
  APPTAINER_ARGS+=(--bind "${INIT_DIR}:/init_ckpt:ro")
  EXTRA+=("training.init_ckpt=/init_ckpt/${INIT_BASE}")
fi
if [[ -n "${WARMUP}" ]]; then
  EXTRA+=("training.lr_warmup_steps=${WARMUP}")
fi
if [[ -n "${VAL_RATIO}" ]]; then
  EXTRA+=("task.dataset.val_ratio=${VAL_RATIO}")
  if [[ "${VAL_RATIO}" == "0" || "${VAL_RATIO}" == "0.0" ]]; then
    EXTRA+=("val_dataloader.num_workers=0" "val_dataloader.persistent_workers=false")
  fi
fi
if [[ "${MONITOR}" == "train_loss" ]]; then
  CKPT_FMT='epoch={epoch:04d}-train_loss={train_loss:.3f}.ckpt'
else
  CKPT_FMT='epoch={epoch:04d}-val_loss={val_loss:.3f}.ckpt'
fi

apptainer exec "${APPTAINER_ARGS[@]}" "${SIF}" \
  accelerate launch --mixed_precision=bf16 --num-processes=1 \
    /opt/umift/PyriteML/train.py --config-name=train_umift_workspace \
    "hydra.searchpath=[file://${SCRIPTS}/configs]" \
    "task=${TASK}" \
    "task.dataset_path=${REL_ZARR}" \
    "task.dataset.action_normalizer_path=${SCRIPTS}/datasets/assets/normalizers/${NORM}" \
    "task.dataset.action_normalizer_sha256=${SHA}" \
    "task.dataset.long_dt_mask_path=${REL_LONG}" \
    "task.dataset.lateral_offset_m=${OFFSET_M}" \
    "task.dataset.lateral_offset_prob=${OFFSET_P}" \
    "task.dataset.exclusion_stats_path=/checkpoints/${RUN_TITLE}/exclusion_stats.json" \
    "task.dataset.pose_jump_flag_path=null" \
    "task.dataset.exclude_episodes=[]" \
    dataloader.batch_size="${BATCH}" \
    dataloader.prefetch_factor=8 \
    dataloader.num_workers=32 \
    val_dataloader.batch_size="${BATCH}" \
    val_dataloader.num_workers=4 \
    val_dataloader.shuffle=True \
    training.num_epochs="${EPOCHS}" \
    training.val_every=5 \
    training.checkpoint_every=5 \
    training.log_gradient_norm=true \
    training.log_per_dim_action_loss=true \
    "checkpoint.topk.monitor_key=${MONITOR}" \
    checkpoint.topk.mode=min \
    "checkpoint.topk.k=${TOPK}" \
    "checkpoint.topk.format_str=\"${CKPT_FMT}\"" \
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
    "logging.name=${RUN_TITLE}" \
    "logging.group=${RUN_NAME}" \
    "logging.tags=[r1rel_local_v2,no_depth,l40s,e200,bs64,valtopk]" \
    "hydra.run.dir=/checkpoints/${RUN_TITLE}" \
    "${EXTRA[@]}"
