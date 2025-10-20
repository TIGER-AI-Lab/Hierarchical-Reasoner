workdir=/media/cheliu/cl_code/hicra_release
export filter=False # dynamic filtering from DAPO/Selective Sample Replay
export temp=1.0
export rewardtype=custom
export lossmode=vanilla
export nsample=16
export basemodelname=math
export ppo_micro=4
export maxlen=30000
export entropy_coeff=0.0 # 0.005 if use entropy_regularization
export rbsz=128
export tbsz=32
export zero=True
export adv=grpo # grpo/hicra
export lr=5e-7
export MODEL_PATH=/vlm_model/Qwen2.5-7B-Base
export tagname=debug
bash ${workdir}/recipe/dapo/multinode_rl.sh
