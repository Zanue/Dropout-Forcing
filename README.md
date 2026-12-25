<div align="center">

# Dropout Forcing
### Unbiased Historical Regularization for Minute-Scale Video Generation

**ICLR 2027**

Zanwei Zhou<sup>1,&#42;</sup> · Yizhen Zhang<sup>2,&#42;</sup> · Xijun Wang<sup>2</sup> · Xiaobo Shu<sup>2</sup> · Ziheng Chen<sup>2</sup><br>
Yuchi Xu<sup>2</sup> · Wenbo Su<sup>2</sup> · Wei Shen<sup>1,†</sup> · Bo Zheng<sup>2</sup>

<sup>1</sup>Shanghai Jiao Tong University &nbsp; <sup>2</sup>Alibaba ATH, Happy Oyster<br>
<sup>&#42;</sup>Equal contribution &nbsp; <sup>†</sup>Corresponding author

[**Project page**](https://zanue.github.io/dropout-forcing/) · [**Paper**](asset/paper-dropout-forcing.pdf)

</div>

## Installation

Use Linux and NVIDIA GPUs with native BF16 support. Install a matching CUDA toolkit and C++ compiler if FlashAttention builds from source.

```bash
git clone https://github.com/Zanue/Dropout-Forcing.git
cd Dropout-Forcing
conda create -n dropout-forcing python=3.10 -y
conda activate dropout-forcing
bash scripts/install.sh
```

For CUDA 12.6, use `CUDA_WHEEL=cu126 bash scripts/install.sh`. The default is CUDA 12.4.

## Training

```bash
bash scripts/download_weights.sh train
NPROC_PER_NODE=8 bash scripts/train_dropout_forcing.sh
```

The [default configuration](configs/dropout_forcing_dmd.yaml) runs 600 iterations with `--train_dropout_rate 0.5`. Gradient accumulation keeps the global batch at 64. With one sample per GPU, 8 GPUs accumulate 8 microbatches per update.

For multiple nodes, set `NNODES`, `MASTER_ADDR`, `MASTER_PORT` and a unique zero-based `NODE_RANK` on each node. Run the same training command on every node.

## Inference

Use a trained checkpoint and a text file with one prompt per line. If you skipped training, run `bash scripts/download_weights.sh inference` to download the shared Wan weights and set `CKPT` to your own checkpoint.

```bash
CKPT=logs/dropout_forcing_dmd/checkpoint_model_000600/model.pt
for seconds in 5 60 240; do
    bash scripts/infer_dropout_forcing.sh \
        --checkpoint_path "$CKPT" --use_ema \
        --data_path prompts/example.txt --seed 42 \
        --duration "$seconds" --inference_keep_ratio 0.5 \
        --output_folder "videos/df_${seconds}s"
done
```

Set `--duration` to `5`, `60` or `240` for a single run. Omit `--use_ema` for checkpoints without EMA weights. Set `NPROC_PER_NODE` to split prompts across GPUs.

## Citation

```bibtex
@misc{zhou2027dropoutforcing,
  title         = {Dropout Forcing: Unbiased Historical Regularization for Minute-Scale Video Generation},
  author        = {Zhou, Zanwei and Zhang, Yizhen and Wang, Xijun and Shu, Xiaobo and Chen, Ziheng and Xu, Yuchi and Su, Wenbo and Shen, Wei and Zheng, Bo},
  year          = {2027},
  archivePrefix = {arXiv},
  eprint        = {}
}
```
