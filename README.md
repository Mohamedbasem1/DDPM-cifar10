# Denoising Diffusion Probabilistic Models (DDPM)

A PyTorch implementation of Denoising Diffusion Probabilistic Models trained on the CIFAR-10 dataset.

## Overview

This project implements a DDPM for image generation, a powerful generative model that gradually removes noise from random data to produce high-quality images. The implementation includes:

- **U-Net Architecture**: A modern U-Net model for noise prediction
- **Multiple Beta Schedules**: Linear, cosine, and sigmoid variance schedules
- **Conditional Generation**: Class-guided image generation with classifier-free guidance
- **Flexible Training**: Configurable hyperparameters and training options

## Dataset

**CIFAR-10**: A dataset of 32×32 RGB images across 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).

- **Training Set**: 50,000 images
- **Test Set**: 10,000 images
- **Download**: Automatically downloaded via `torchvision.datasets.CIFAR10`

The dataset is loaded during training and not included in the repository.

## Project Structure

```
├── ex02_main.py              # Main training and sampling script
├── ex02_model.py             # U-Net architecture
├── ex02_diffusion.py         # Diffusion process and beta schedules
├── ex02_helpers.py           # Utility functions
├── ex02_plot_schedules.py    # Beta schedule visualization
├── ex02_tests.py             # Unit tests
├── ex02_test_values.pt       # Test data
├── __init__.py               # Package initialization
├── plots/                    # Generated samples output directory
└── README.md                 # This file
```

## Requirements

- Python 3.8+
- PyTorch
- torchvision
- numpy
- einops
- tqdm

Install dependencies:

```bash
pip install torch torchvision numpy einops tqdm
```

## Usage

### Training the Model

Train a DDPM on CIFAR-10 with default settings:

```bash
python ex02_main.py --epochs 5 --batch_size 64
```

### Training Options

```
--batch_size        Batch size for training (default: 64)
--timesteps         Number of diffusion timesteps (default: 100)
--epochs            Number of training epochs (default: 5)
--lr                Learning rate (default: 0.003)
--schedule          Beta schedule type: linear, cosine, or sigmoid (default: linear)
--no_cuda           Disable CUDA training
--log_interval      Log training status every N batches (default: 100)
--save_model        Save model checkpoint
--run_name          Name for the run (default: DDPM)
--dry_run           Quick test run on single batch
```

### Example Commands

Train with cosine beta schedule:

```bash
python ex02_main.py --schedule cosine --epochs 10 --batch_size 32
```

Train and save the model:

```bash
python ex02_main.py --save_model --run_name my_ddpm
```

Quick test run:

```bash
python ex02_main.py --dry_run --epochs 1
```

## Features

### Beta Schedules

The model supports three variance schedules that control the noise addition process:

- **Linear**: Standard schedule from the original DDPM paper
- **Cosine**: Smoother schedule that may improve sample quality
- **Sigmoid**: Alternative parameterization

Visualize schedules:

```bash
python ex02_plot_schedules.py
```

### Conditional Generation

The model supports class-conditional image generation:

- Unconditional sampling (guidance scale w=0)
- Conditional sampling for each CIFAR-10 class
- Classifier-free guidance with tunable guidance scales

### Model Architecture

The U-Net model features:

- Residual blocks with sinusoidal position embeddings
- Cross-attention for class conditioning
- Weight-standardized convolutions
- Group normalization

## Testing

Run the unit test suite:

```bash
python ex02_tests.py
```

## References

This implementation is based on:

- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) - Ho et al., 2020
- [Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672) - Nichol & Dhariwal, 2021
- [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) - Ho & Salimans, 2022
- [Hugging Face Annotated Diffusion](https://huggingface.co/blog/annotated-diffusion)
- [Denoising Diffusion PyTorch](https://github.com/lucidrains/denoising-diffusion-pytorch)

## Notes

- The model uses CIFAR-10, which is automatically downloaded to the default torchvision data directory
- Generated samples are saved to the `plots/` directory during training
- Training on GPU (CUDA) is recommended for reasonable training time

## License

Educational use - FAU Advanced Deep Learning Exercise 02
