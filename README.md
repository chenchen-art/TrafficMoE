# TrafficMoE

TrafficMoE is a traffic-aware mixture-of-LoRA-experts framework for multi-task network traffic analysis. It combines a shared traffic expert, task-specialized experts, and a learned router while keeping the LLM backbone frozen.

This repository provides the core implementation and scripts for training and evaluating. Pretrained checkpoints and the CN-CERT traffic dataset are distributed separately through the project release.

## Repository Structure

```text
TrafficMoE-release/
├── FastChat/                  # Data preprocessing and staged training
├── peft/                      # TrafficMoE LoRA experts and router
├── scripts/
│   ├── train.sh              # Training entry point
│   └── eval.sh               # Inference entry point
└── requirements.txt
```

## Installation

The reference environment uses Python 3.9, PyTorch 2.2.1, and Transformers 4.37.2.

```bash
conda create -n trafficmoe python=3.9 -y
conda activate trafficmoe

pip install -r requirements.txt
pip install -e ./peft
```

Obtain the LLaMA-2-7B-HF backbone separately and store it outside this repository.


## Checkpoints and CN-CERT Data

The following files are available from the [GitHub release](https://github.com/chenchen-art/TrafficMoE/releases/tag/v1.0.0):

- `checkpoints.zip`: shared-expert, task-expert, router, and final TrafficMoE checkpoints.
- `cncert_traffic.zip`: CN-CERT traffic used in the real-world evaluation.

