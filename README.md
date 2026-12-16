# Done or Gone Wrong, at a Glance: An Online Judge for Closed-Loop Embodied Agents

<p align="center">
  <a href="https://glancer-project.github.io"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.24607"><img src="https://img.shields.io/badge/arXiv-2612.24607-b31b1b.svg" alt="arXiv"></a>
  <a href="https://huggingface.co/AlexLi0228/Glancer-4B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Glancer--4B-yellow" alt="Model Weights"></a>
  <a href="https://huggingface.co/datasets/AlexLi0228/Glancer-Anomaly-50K"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Glancer--Anomaly--50K-yellow" alt="Dataset"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
</p>

**Glancer** is a fast, policy-agnostic 4B online execution judge for closed-loop embodied agents. From recent camera frames and concise text context, it answers both runtime questions under a single probabilistic interface in one forward pass:

- **Subtask completion** (`comp`): *Is the current subtask complete?* (4 frames per native camera view, spaced 0.5 s apart)
- **Execution anomaly** (`anom`): *Has something gone wrong?* (8 frames, spaced 0.25 s apart)

With streaming inference acceleration, Glancer runs at **29.0 ms per check (34.5 FPS)** on a single A800 GPU (**52.4 ms / 19.08 FPS** for standalone single-query checks), enabling high-frequency visual monitoring while invoking a slow high-level VLM brain only when needed.

<p align="center">
  <img src="assets/query_format.png" alt="Glancer unified online query format" width="90%">
</p>

---

## News

- **[2026-12]** Paper ([arXiv:2612.24607](https://arxiv.org/abs/2612.24607)), project page, accelerated inference code, evaluation suite, model weights ([`AlexLi0228/Glancer-4B`](https://huggingface.co/AlexLi0228/Glancer-4B)), and failure dataset ([`AlexLi0228/Glancer-Anomaly-50K`](https://huggingface.co/datasets/AlexLi0228/Glancer-Anomaly-50K)) released.

---

## Repository Structure

```text
glancer/
├── glancer/          # Core query formatting, prompt templates, standard & accelerated inference
├── scripts/          # Quick-start demo and throughput benchmark scripts
├── eval/             # Offline benchmark evaluation suite and metric calculation
├── train/            # Single-pass option-logit LoRA fine-tuning script and config
├── data/             # Failure dataset schema and download instructions
├── examples/         # Lightweight sample clips for quick verification
├── pyproject.toml
└── LICENSE
```

---

## Installation

### 1. Base environment (standard PyTorch / HuggingFace inference)

```bash
git clone https://github.com/Jackie-Li-0228/Glancer.git
cd Glancer
conda create -n glancer python=3.10 -y
conda activate glancer
pip install -e .
```

### 2. Accelerated & streaming inference (optional, recommended for closed-loop deployment)

```bash
pip install -e ".[accel]"
```

### 3. Evaluation dependencies (optional)

```bash
pip install -e ".[eval]"
```

---

## Quick Start

### Subtask completion check

```bash
python scripts/demo.py \
  --model AlexLi0228/Glancer-4B \
  --mode comp \
  --video examples/cup_completion.mp4 \
  --instruction "Place the drinking cup onto the ceramic plate." \
  --subtask "Place the drinking cup onto the ceramic plate." \
  --end-time 3.14
```

### Execution anomaly check

```bash
python scripts/demo.py \
  --model AlexLi0228/Glancer-4B \
  --mode anom \
  --video examples/bottle_anomaly.mp4 \
  --instruction "General pickup." \
  --end-time 3.30
```

Add `--accel` to either command to run with the CUDA-graph accelerated backend.

### Latency & throughput benchmark

```bash
# Single-query accelerated inference (52.4 ms / 19.08 FPS on A800)
python scripts/benchmark.py --model AlexLi0228/Glancer-4B --mode single

# Streaming closed-loop inference (29.0 ms / 34.5 FPS on A800)
python scripts/benchmark.py --model AlexLi0228/Glancer-4B --mode streaming
```

---

## Recommended Thresholding

Glancer outputs a calibrated scalar probability $p_t \in [0, 1]$ per check. Because the ideal operating point depends on the camera setup, task, and false-alarm tolerance, we recommend choosing $\tau$ by use case:

- **Offline balanced benchmarks**: start with $\tau = 0.50$ (equivalent to option `argmax`); AUROC is threshold-free.
- **Online closed-loop & real-robot deployment**: calibrate $\tau$ on a small set of normal (failure-free) rollouts to match your target false-alarm rate, and optionally require $k$ consecutive checks above $\tau$ to suppress single-tick jitter:
  - *Subtask completion (`comp`)*: a practical starting range is $\tau \in [0.50, 0.80]$.
  - *Execution anomaly (`anom`)*: a practical starting range is $\tau \in [0.90, 0.95]$ with $k = 2$ consecutive checks (as used in our zero-shot real-robot evaluation).

---

## Evaluation

See [`eval/README.md`](eval/README.md) for benchmark preparation and reproduction commands.

## Training

See [`train/README.md`](train/README.md) and [`train/config.yaml`](train/config.yaml) for the single-pass option-logit LoRA fine-tuning recipe (`Qwen3.5-4B`, LoRA rank 32).

---

## Model Weights & Dataset

| Artifact | Link | Description |
| --- | --- | --- |
| **Glancer-4B** | [`AlexLi0228/Glancer-4B`](https://huggingface.co/AlexLi0228/Glancer-4B) | Merged Qwen3.5-4B online judge weights (12,000-step checkpoint) |
| **Glancer-Anomaly-50K** | [`AlexLi0228/Glancer-Anomaly-50K`](https://huggingface.co/datasets/AlexLi0228/Glancer-Anomaly-50K) | 50,817 temporally labeled failure events and 12,318 self-collected rollout videos across RoboDojo, RoboTwin 2.0, and RoboCasa |

---

## Citation

```bibtex
@article{li2026glancer,
  title   = {Done or Gone Wrong, at a Glance: An Online Judge for Closed-Loop Embodied Agents},
  author  = {Xudong Li and Wenqi Guo and Yingxiang Xu and Xueyuan Wei and Kaiwen Song and
             Xijie Yang and Junting Dong and Haoyu Guo and Chunhua Shen and Mulin Yu and Tao Lu},
  journal = {arXiv preprint arXiv:2612.24607},
  year    = {2026}
}
```

---

## Acknowledgements

Glancer builds upon [Qwen3.5-4B](https://huggingface.co/Qwen) and benefits from public embodied benchmarks and datasets including RoboDojo, RoboTwin 2.0, RoboCasa, LIBERO, and RoboCerebra.

## License

This codebase is released under the [MIT License](LICENSE). Model weights and third-party datasets remain subject to their respective original licenses.
