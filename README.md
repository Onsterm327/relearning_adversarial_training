# Improving Adversarial Robustness by Mitigating Instability through Relearning

**ECCV 2026**

Authors: Yi Zeng, Ling Zhou, Ruilong Yu, Qihe Liu, and Shijie Zhou

## Citation

If you find our methods useful, please consider citing:

```bibtex
@inproceedings{zeng2026improving,
  title={Improving Adversarial Robustness by Mitigating Instability through Relearning},
  author={Yi Zeng and Ling Zhou and Ruilong Yu and Qihe Liu and Shijie Zhou},
  booktitle={European Conference on Computer Vision},
  year={2026}
}
```

## Prerequisites

- Python 3.8+
- PyTorch 2.0+
- torchvision 0.28+
- numpy

Install dependencies:

```bash
pip install torch torchvision numpy
```

## Supported Methods

| Flag | Method | Description |
|------|--------|-------------|
| `at` | PGD-AT | Standard PGD adversarial training (Madry et al.) |
| `at_te` | PGD-AT+TE | PGD with temporal ensembling |
| `at_relearning` | PGD-AT+Relearning | PGD with our relearning method |
| `trades` | TRADES | TRADES (Zhang et al.) |
| `trades_relearning` | TRADES+Relearning | TRADES with our relearning method |
| `mart` | MART | MART (Wang et al.) |
| `mart_relearning` | MART+Relearning | MART with our relearning method |

## Training

Default attack parameters: ε = 8/255, PGD-10 steps, step size = 2/255, L∞ norm.

### On CIFAR-10

```bash
# PGD-AT
python main.py --loss-type at --dataset cifar10 --epochs 200

# PGD-AT+TE
python main.py --loss-type at_te --dataset cifar10 --epochs 200

# PGD-AT+Relearning
python main.py --loss-type at_relearning --dataset cifar10 --epochs 200 \
    --start-es 90 --end-es 150 --gamma 0.5 --reg-weight 30
```

### On CIFAR-100

```bash
# PGD-AT
python main.py --loss-type at --dataset cifar100 --epochs 200

# PGD-AT+Relearning
python main.py --loss-type at_relearning --dataset cifar100 --epochs 200 \
    --start-es 90 --end-es 150 --gamma 0.5 --reg-weight 30
```

### On SVHN

```bash
# PGD-AT
python main.py --loss-type at --dataset svhn --epochs 200 --lr 0.01

# PGD-AT+Relearning
python main.py --loss-type at_relearning --dataset svhn --epochs 200 --lr 0.01 \
    --start-es 90 --end-es 150 --gamma 0.5 --reg-weight 30
```

> **Note:** SVHN uses a lower learning rate (`--lr 0.01`) and does **not** apply horizontal flip augmentation, as digits are not flip-invariant.

### Weight Averaging (WA)

Add `--wa 1` to any command to enable exponential model weight averaging for improved robustness:

```bash
python main.py --loss-type at_relearning --dataset cifar10 --epochs 200 \
    --start-es 90 --end-es 150 --gamma 0.5 --reg-weight 30 --wa 1
```

## Key Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--loss-type` | `at_relearning` | Training method (see table above) |
| `--model` | `ResNet18` | Model architecture (`ResNet18` or `wrn-28-10-swish`) |
| `--dataset` | `cifar10` | Dataset (`cifar10`, `cifar100`, `svhn`) |
| `--epochs` | 200 | Number of training epochs |
| `--batch-size` | 128 | Batch size |
| `--lr` | 0.1 | Initial learning rate (0.01 for SVHN) |
| `--lr-policy` | `step` | LR schedule (`step` or `cosinew`) |
| `--lr-milestones` | `[100, 150]` | Milestones for step LR decay |
| `--epsilon` | 8/255 | Perturbation bound |
| `--num-steps` | 10 | PGD steps during attack generation |
| `--step-size` | 2/255 | PGD step size |
| `--norm` | `linf` | Norm constraint (`linf` or `l2`) |
| `--beta` | 6.0 | Regularization for TRADES / MART |
| `--wa` | 0 | Enable weight averaging |
| `--start-es` | 90 | Start epoch of relearning |
| `--end-es` | 150 | End epoch of relearning ramp-up |
| `--gamma` | 0.5 | Merging weight for Relearning soft labels |
| `--reg-weight` | 30 | Weight for relearning consistency loss |
| `--model-dir` | `./model-cifar-...` | Directory for saving checkpoints |
| `--save-freq` | 1 | Checkpoint save frequency (epochs) |

## Acknowledgments

This project builds upon code from the following repositories:

- [memorization-AT](https://github.com/dongyp13/memorization-AT) — "Boosting Adversarial Robustness via Controlling the Memorization of Misclassified Examples"
- [AWP](https://github.com/csdongxian/AWP) — "Adversarial Weight Perturbation Helps Robust Generalization"
