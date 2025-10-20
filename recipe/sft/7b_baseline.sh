#!/usr/bin/env bash
set -xeuo pipefail
# source /home/ma-user/anaconda3/bin/activate
# conda activate logic
export WANDB_API_KEY="d326842cab9a5829acb3a8ac4dd27df9ce54aed4"
export SWANLAB_API_KEY='iTjHP8OAfepmyjJc0IzcS'
# export VLLM_USE_V1=1

project_name='Qwen2.5-B'

explore=False
adv_estimator=grpo

use_kl_in_reward=False
kl_coef=0.001
use_kl_loss=False
kl_loss_coef=0.0

clip_ratio_low=0.2
clip_ratio_high=0.2

max_prompt_length=$((512 * 1))
max_response_length=$((512 * 6))
enable_overlong_buffer=False
overlong_buffer_len=512
overlong_penalty_factor=1.0
entropy="none"
loss_agg_mode="token-mean"
loss_mode="vanilla"
enable_filter_groups=False
filter_groups_metric=acc
max_num_gen_batches=2
bsz=256
train_prompt_mini_bsz=32
n_resp_per_prompt=8
max_token=1000
exp_name=writingsft_bsz${bsz}_ml${max_token}
export TRAIN_FILE=/home/ma-user/work/haozhe/workspace/Entropy-Mechanism-of-RL/data/writing/LongWriter-6k/writing_train.parquet
export VAL_FILE=/home/ma-user/work/haozhe/workspace/Entropy-Mechanism-of-RL/data/writing/LongWriter-6k/writing_val.parquet

export CKPTS_DIR=/home/ma-user/work/haozhe/workspace/Entropy-Mechanism-of-RL/outputs/${exp_name}
export MODEL_PATH=/home/ma-user/work/haozhe/workspace/Entropy-Mechanism-of-RL/base_models/Qwen3-8B
export RAY_DATA_HOME=/home/ma-user/work/haozhe/workspace/Entropy-Mechanism-of-RL/verl
export NNODES=1
# Ray
RAY_ADDRESS=${RAY_ADDRESS:-"http://localhost:8265"}
WORKING_DIR=${WORKING_DIR:-"${PWD}"}
RUNTIME_ENV=${RUNTIME_ENV:-"${WORKING_DIR}/verl/trainer/runtime_env.yaml"}
NNODES=${NNODES:-4}
# Paths
RAY_DATA_HOME=${RAY_DATA_HOME:-"${HOME}/verl"}
MODEL_PATH=${MODEL_PATH:-"/YOUR_MODELPATH"}
CKPTS_DIR=${CKPTS_DIR:-"/YOUR_CKPTS_PATH"}
TRAIN_FILE=${TRAIN_FILE:-"/YOUR_TRAIN_FILE_PATH"}
TEST_FILE=${TEST_FILE:-["/YOUR_TRAIN_FILE_PATH"]}

# Algorithm
temperature=1.0
top_p=1.0
top_k=-1 # 0 for HF rollout, -1 for vLLM rollout
ppo_kl_coef=1
k_percent=0.2

# Mathematically equivalent
use_dynamic_bsz=True
infer_micro_batch_size=null
train_micro_batch_size=null
offload=False
ngpus=8
torchrun --standalone --nnodes=1 --nproc_per_node=8 -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$TRAIN_FILE \
    data.val_files=$VAL_FILE \
    data.train_batch_size=$bsz \
    data.prompt_key=question \
    data.response_key=solution \
    data.micro_batch_size_per_gpu=1 \
    data.max_length=${max_token} \
    data.truncation=right \
    model.partial_pretrain=$MODEL_PATH \
    trainer.default_local_dir=$CKPTS_DIR \
    trainer.project_name=writing-sft \
    trainer.experiment_name=$exp_name \
    trainer.total_epochs=4 \
    trainer.logger=['console']

# HYDRA_FULL_ERROR=1 python -m recipe.dapo.main_dapo \
#     data.train_files="${TRAIN_FILE}" \
#     data.val_files=${TEST_FILE} \
#     data.prompt_key=prompt \
#     data.truncation='left' \
#     data.filter_overlong_prompts=False \
#     data.max_prompt_length=${max_prompt_length} \
#     data.max_response_length=${max_response_length} \
#     data.gen_batch_size=${gen_prompt_bsz} \
#     data.train_batch_size=${train_prompt_bsz} \
#     data.return_raw_chat=True \
#     data.shuffle=False \
#     +data.explore=$explore \
#     +data.min_pixels=0 \
#     +data.max_pixels=0 \
#     +data.video_fps=0 \
#     +algorithm.bonus_ratio=0.2 \
#     actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
#     actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
#     actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
#     actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
#     actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
#     actor_rollout_ref.actor.clip_ratio_c=10.0 \
#     actor_rollout_ref.actor.loss_mode=${loss_mode} \
#     actor_rollout_ref.actor.k_percent=${k_percent} \
#     actor_rollout_ref.actor.ppo_kl_coef=${ppo_kl_coef} \
#     actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
#     actor_rollout_ref.rollout.mode=sync \
#     algorithm.norm_adv_by_std_in_grpo=False \
#     algorithm.adv_estimator=${adv_estimator} \
#     algorithm.use_kl_in_reward=${use_kl_in_reward} \
#     algorithm.kl_ctrl.kl_coef=${kl_coef} \
#     algorithm.filter_groups.enable=${enable_filter_groups} \
#     algorithm.filter_groups.metric=${filter_groups_metric} \
#     algorithm.filter_groups.max_num_gen_batches=${max_num_gen_batches} \
#     +algorithm.ase=True \
#     +algorithm.sse=False \
#     data.zero=False \
#     actor_rollout_ref.model.use_remove_padding=True \
#     actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
#     actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
#     actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
#     actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${max_token} \
#     actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${max_token} \
#     actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${max_token} \
#     actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
#     actor_rollout_ref.model.path="${MODEL_PATH}" \
#     actor_rollout_ref.model.enable_gradient_checkpointing=True \
#     actor_rollout_ref.actor.optim.lr=1e-6 \
#     actor_rollout_ref.actor.optim.weight_decay=0 \
#     actor_rollout_ref.actor.optim.warmup_style=constant \
#     actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
#     actor_rollout_ref.actor.ppo_micro_batch_size=${train_micro_batch_size} \
#     actor_rollout_ref.actor.fsdp_config.param_offload=${offload} \
#     actor_rollout_ref.actor.fsdp_config.optimizer_offload=${offload} \
#     actor_rollout_ref.actor.entropy_coeff=0.0001 \
#     +actor_rollout_ref.actor.explore_loss=segment_entropy_noexp \
#     actor_rollout_ref.actor.grad_clip=1.0 \
#     actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
#     actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
#     actor_rollout_ref.rollout.gpu_memory_utilization=0.85 \
#     actor_rollout_ref.rollout.log_prob_micro_batch_size=${infer_micro_batch_size} \
#     actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
#     actor_rollout_ref.rollout.enable_chunked_prefill=True \
#     actor_rollout_ref.rollout.max_num_batched_tokens=${max_token} \
#     actor_rollout_ref.rollout.temperature=${temperature} \
#     actor_rollout_ref.rollout.top_p=${top_p} \
#     actor_rollout_ref.rollout.top_k="${top_k}" \
#     actor_rollout_ref.rollout.val_kwargs.temperature=${temperature} \
#     actor_rollout_ref.rollout.val_kwargs.top_p=${top_p} \
#     actor_rollout_ref.rollout.val_kwargs.top_k=${top_k} \
#     actor_rollout_ref.rollout.val_kwargs.do_sample=False \
#     actor_rollout_ref.rollout.val_kwargs.n=1 \
#     actor_rollout_ref.ref.log_prob_micro_batch_size=${infer_micro_batch_size} \
#     actor_rollout_ref.ref.fsdp_config.param_offload=${offload} \
#     actor_rollout_ref.ref.ulysses_sequence_parallel_size=1 \
#     actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
#     reward_model.reward_manager=dapo \
#     reward_model.overlong_buffer.enable=${enable_overlong_buffer} \
#     reward_model.overlong_buffer.len=${overlong_buffer_len} \
#     reward_model.overlong_buffer.penalty_factor=${overlong_penalty_factor} \
#     trainer.logger=['console'] \
#     trainer.project_name="${project_name}" \
#     trainer.experiment_name="${exp_name}" \
#     trainer.n_gpus_per_node=8 \
#     trainer.nnodes="${NNODES}" \
#     trainer.val_before_train=False \
#     trainer.test_freq=1 \
#     trainer.save_freq=32 \
#     trainer.total_epochs=1000 \
#     trainer.default_local_dir="${CKPTS_DIR}" \
#     +trainer.entropy_minimization=${entropy} \
#     trainer.validation_data_dir=${CKPTS_DIR}/val \
#     trainer.resume_mode=disable
