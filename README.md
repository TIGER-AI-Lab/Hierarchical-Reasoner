

# Emergent Hierarchical Reasoning in LLMs through Reinforcement Learning [ICLR26]

[Haozhe Wang<sup>♠,♥,♦</sup>](https://haozheh3.github.io), 
Qixin Xu<sup>♥,♦</sup>, 
Che Liu<sup>♤</sup>, 
Junhong Wu<sup>♡</sup>, 
[<sup>†</sup>Fangzhen Lin<sup>♠</sup>](https://cse.hkust.edu.hk/~flin/), 
[<sup>†</sup>Wenhu Chen<sup>♥</sup>](https://wenhuchen.github.io/)

HKUST<sup>♠</sup>, 
University of Waterloo<sup>♥</sup>, 
M‑A‑P<sup>♦</sup>, 
Tsinghua University<sup>♣</sup>, 
Imperial College London<sup>♤</sup>, 
UCAS<sup>♡</sup>*


[![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/pdf/2509.03646) [![Hugging Face Collection](https://img.shields.io/badge/Models-fcd022?style=for-the-badge&logo=huggingface&logoColor=000)](https://huggingface.co/collections/TIGER-Lab/hierarchical-reasoner-68c183451eadc248ee43ff59)


## 📖 TL;DR
Reinforcement Learning (RL) has been a game-changer for teaching LLMs complex reasoning, but how it works has been a mystery. Puzzling behaviors like sudden "aha moments," and performance boosts from longer answers ("length-scaling") have been observed, but not understood.

In this work, we reveal that these are not random quirks. They are the hallmarks of **an emergent reasoning hierarchy, where the model learns to reason much like a human: by separating high-level strategic planning from low-level procedural execution.** We show this process unfolds in two overlapping phases and leverage this insight to create a more efficient RL algorithm.

<p align="center">
<img src="images/teaser.png" width=100%/>
</p>

# Installation
We follow the installation of [VeRL](https://github.com/volcengine/verl) and use `transformers==4.52.4`.

A detailed environment config is provided [here](requirements.txt) (requirements.txt).

# Training
We provide bash scripts in `example_scripts`.
They support multinode training on LLama-3, Qwen2.5-Base, Qwen3-Base, Qwen3-Instruct, MiMO-VL-Instruct, Qwen2.5-VL-Instruct.

Set the following:
```
export WANDB_API_KEY=""
export workdir=/path/to/this/repo
export trainfile=/download/from/hf
export valfile=/download/from/hf
export WORLD_SIZE=/how/many/nodes
export RANK=/rank/index/of/the/current/node
```

# Datasets
Download the train and dev set from the huggingface
- For VL experiments: JasperHaozhe/HICRA_RLDATA_VL_ViRL7B
- For Math experiments: JasperHaozhe/HICRA_RLDATA_Math


## 🍊 Citation

If you find our work useful for your research, please consider citing our paper:

```bibtex
@article{wang2025emergent,
  title={Emergent Hierarchical Reasoning in LLMs through Reinforcement Learning},
  author={Wang, Haozhe and Xu, Qixin and Liu, Che and Wu, Junhong and Lin, Fangzhen and Chen, Wenhu},
  journal={arXiv preprint:2509.03646},
  year={2025}
}
```
