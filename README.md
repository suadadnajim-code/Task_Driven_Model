
# Beyond Fixed Architectures: A Unified Task-Configurable Multiwavelet Framework for CT Image Restoration

**Authors:** Sudad Najim Abed and Waleed Ameen Mahmoud Al-Jawher

## 1. Overview

This repository provides the implementation of a unified task-configurable multiwavelet framework for chest computed tomography (CT) image restoration, addressing three restoration tasks:

- Image super-resolution (×4)
- Gaussian denoising
- Motion deblurring

The proposed framework integrates Geronimo–Hardin–Massopust (GHM) multiwavelet decomposition, configurable CNN and Mamba branches, adaptive gated fusion, low-frequency-guided alignment, frequency-collaborative refinement (FCR), full-resolution refinement (FRR), and FiLM-based task conditioning.

Rather than employing a fixed architecture across different restoration tasks, the framework enables task-dependent architectural configuration within a common architectural foundation. Each task-specific model is independently trained using its selected configuration.

The repository includes the model implementation, training and evaluation procedures, pretrained generator weights, quantitative test results, and computational efficiency measurements.

## 2. Task-Dependent Architectural Configurations

The selected architectural configurations were established through systematic ablation studies across the three restoration tasks.

| Architectural Component | SR | Denoising | Deblurring |
|---|:---:|:---:|:---:|
| GHM Multiwavelet | ✓ | ✓ | ✓ |
| CNN Branch | ✓ | ✓ | ✓ |
| Mamba Branch | ✓ | — | ✓ |
| Gated Fusion | ✓ | — | ✓ |
| LF-Guided Alignment | ✓ | ✓ | ✓ |
| FCR | — | ✓ | ✓ |
| FRR | — | ✓ | ✓ |
| FiLM Conditioning | ✓ | ✓ | ✓ |
| SR Head | ✓ | — | — |
| Adversarial Training | ✓ | ✓ | ✓ |

The framework supports two architectural configuration modes:

- **Automatic mode:** activates the predefined architectural configuration corresponding to the selected restoration task.
- **Manual mode:** enables explicit configuration of architectural components for ablation studies and further investigations.

Automatic mode refers to predefined task-dependent component selection rather than neural architecture search or dynamic architecture adaptation during inference.

## 3. Repository Structure

```text
Task_Driven_Model/
├── Task_Driven_Model.ipynb
├── Model_Complexity.ipynb
├── requirements.txt
├── README.md
│
├── Dataset/
│   └── README.md
│
├── Results/
│   ├── SR-Test_Results.csv
│   ├── Denoising_Test_Results.csv
│   └── Deblurring_Test_Results.csv
│
└── Complexity_Results/
    ├── SR/
    ├── Denoising/
    ├── Deblurring/
    ├── all_tasks_complexity_summary.csv
    └── publication_complexity_table.csv
```

| File or Directory | Description |
|---|---|
| Task_Driven_Model.ipynb | Unified model architecture, training, and evaluation procedures |
| Model_Complexity.ipynb | Parameter counting and inference-time measurement |
| requirements.txt | Python package versions used in the experimental environment |
| Dataset/ | Dataset preparation instructions and degradation protocols |
| Results/ | Quantitative test results for the three restoration tasks |
| Complexity_Results/ | Detailed and consolidated computational efficiency results |
| GitHub Releases | Pretrained generator checkpoints |

The pretrained weights are distributed separately through GitHub Releases. Local experiment directories are created during training or checkpoint preparation.

## 4. Experimental Environment

The experiments were conducted using the following environment:

| Component | Specification |
|---|---|
| Operating System | Ubuntu 22.04 (WSL2) |
| Python | 3.10.12 |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU |
| PyTorch | 2.11.0+cu128 |
| Torchvision | 0.26.0+cu128 |
| CUDA (PyTorch build) | 12.8 |
| NumPy | 1.26.4 |
| Mamba-SSM | 2.3.2.post1 |
| Causal Conv1D | 1.6.2.post1 |

## 5. Installation

Clone the repository:

```bash
git clone https://github.com/suadadnajim-code/Task_Driven_Model.git
cd Task_Driven_Model
```

Create and activate a Python environment:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

Prepare the installation tools:

```bash
python -m pip install --upgrade pip setuptools wheel
```

Install the CUDA-compatible PyTorch packages:

```bash
python -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

Install the remaining dependencies according to `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

Mamba-SSM and Causal Conv1D require compatible PyTorch and CUDA builds. Installation from source may require a compatible CUDA toolkit, compiler, and additional build dependencies.

The listed package versions correspond to the experimental environment. Required package imports were verified in that environment; installation in a fresh environment has not been independently validated. Platform-specific dependency adjustments may be necessary.

Use the corresponding Python environment as the notebook kernel.

## 6. Dataset

The experiments were conducted using the MosMed-L chest CT dataset, derived from MosMedData.

**Dataset source:**

https://www.kaggle.com/datasets/quinn777/mosmedlm

The dataset contains 5,550 grayscale CT images from 1,110 CT studies. The reference images were resized to 352 × 352 pixels and partitioned at the patient level to prevent data leakage.

Two dataset versions were employed:

| Subset | Patients | Full Dataset | Reduced Dataset |
|---|---:|---:|---:|
| Training | 777 | 3885 | 1554 |
| Validation | 111 | 555 | 222 |
| Testing | 222 | 1110 | 444 |
| Total | 1110 | 5550 | 2220 |

The full dataset contains five slices per patient, whereas the reduced dataset contains two selected slices per patient.

The full dataset was used for the super-resolution comparative experiments. The reduced dataset was used for denoising, motion deblurring, and architectural ablation studies across all three tasks.

The restoration tasks were evaluated under the following degradation conditions:

| Task | Degradation | Test Input | Target |
|---|---|---|---|
| Super-resolution | Bicubic downsampling ×4 | 88 × 88 | 352 × 352 |
| Denoising | Gaussian noise, sigma = 25 | 352 × 352 | 352 × 352 |
| Deblurring | Linear motion blur, length = 15 | 352 × 352 | 352 × 352 |

Dataset images are not distributed with this repository. Detailed preparation instructions are available in [Dataset/README.md](Dataset/README.md).

Exact reproduction requires the original patient partitions, selected slices, and stored low-resolution test images.

## 7. Model Training

Open `Task_Driven_Model.ipynb` and execute the model architecture cell before configuring the training cell.

### Task Selection

The restoration task is specified using `TASK_ID`.

| TASK_ID | Restoration Task |
|---:|---|
| 0 | Super-resolution |
| 1 | Denoising |
| 2 | Motion deblurring |

### Automatic Configuration

To train the proposed task-specific configuration, set:

```python
TASK_ID = 0
ARCHITECTURE_MODE = "auto"
EXPERIMENT_NAME = "Proposed-123"

TRAINING_SEED = 123
VALIDATION_SEED = 123
```

Set `TASK_ID` according to the required restoration task. Leave all manual architectural overrides set to `None` when using automatic mode.

### Manual Configuration

For architectural ablation experiments, set:

```python
ARCHITECTURE_MODE = "manual"
```

Specify the desired architectural settings, including:

- Wavelet type
- Feature modeling branch
- Fusion mechanism
- LF-guided alignment
- Frequency-collaborative refinement
- Full-resolution refinement
- Task conditioning
- Adversarial training weight

Use a unique experiment name for each configuration.

### Training Settings

| Parameter | Value |
|---|---|
| Epochs | 30 |
| Batch Size | 2 |
| Training Input Size | 88 × 88 |
| Optimizer | Adam |
| Adam Betas | (0.5, 0.99) |
| Generator Learning Rate | 1.5 × 10⁻⁴ |
| Discriminator Learning Rate | 1 × 10⁻⁴ |
| EMA Decay | 0.999 |
| Charbonnier Loss Weight | 1.15 |
| SSIM Loss Weight | 0.15 |
| Adversarial Loss Weight | 0.002 |
| Checkpoint Selection | Best Validation PSNR |

The default training configuration expects the reduced dataset containing 1,554 training images and 222 validation images.

For the full super-resolution comparative experiments, configure the full dataset paths and adjust the corresponding dataset count checks to 3,885 training images and 555 validation images.

Training outputs are stored in the local `Experiments/` directory.

## 8. Pretrained Models

The pretrained generator checkpoints corresponding to the proposed task-dependent configurations are available in [Release v1.0.0](https://github.com/suadadnajim-code/Task_Driven_Model/releases/tag/v1.0.0).

| Task | Training Seed | Download |
|---|---:|---|
| Super-resolution ×4 | 123 | [SR.rar](https://github.com/suadadnajim-code/Task_Driven_Model/releases/download/v1.0.0/SR.rar) |
| Gaussian Denoising | 123 | [Denoising.rar](https://github.com/suadadnajim-code/Task_Driven_Model/releases/download/v1.0.0/Denoising.rar) |
| Motion Deblurring | 123 | [Deblurring.rar](https://github.com/suadadnajim-code/Task_Driven_Model/releases/download/v1.0.0/Deblurring.rar) |

Each archive provides the pretrained generator checkpoint:

```text
best_generator.pt
```

Download and extract the archive corresponding to the required restoration task using a RAR-compatible extraction utility.

The checkpoint contains the learned generator parameters and saved configuration used to reconstruct the corresponding architecture.

The saved experiment name can be inspected using:

```python
import torch

checkpoint = torch.load(
    "path/to/best_generator.pt",
    map_location="cpu",
    weights_only=True
)

print(checkpoint["cfg"].get("experiment_name", "Full"))
```

For experiments with a saved name other than `Full`, organize the extracted checkpoint as follows:

```text
Experiments/
└── Task/
    └── Ablation/
        └── Experiment_Name/
            └── best_generator.pt
```

Replace `Task` with `SR`, `Denoising`, or `Deblurring`, and replace `Experiment_Name` with the exact experiment name stored in the checkpoint.

For a saved experiment name of `Full`, place the checkpoint directly in:

```text
Experiments/Task/best_generator.pt
```

## 9. Model Evaluation

The evaluation procedure is provided in `Task_Driven_Model.ipynb`.

To evaluate a pretrained model:

1. Prepare the dataset according to `Dataset/README.md`.
2. Download and extract the corresponding pretrained checkpoint.
3. Place the checkpoint in the expected experiment directory.
4. Execute the model architecture cell.
5. Configure and execute the evaluation cell.

Set the evaluation parameters according to the selected task and saved experiment name:

```python
TASK_ID = 0
EXPERIMENT_NAME = "saved_experiment_name"
EVALUATION_SEED = None
```

When `EVALUATION_SEED` is set to `None`, the saved training seed is used.

The evaluation procedure reconstructs the generator architecture from the saved checkpoint configuration and performs strict parameter loading.

The default evaluation configuration uses the reduced test dataset containing 444 images.

To reproduce the full super-resolution comparative evaluation, use the full test dataset containing 1,110 images and adjust the test directory and corresponding image count checks. The stored low-resolution images should be located in:

```text
Dataset/Full/test/LR_test_88/
```

### Evaluation Metrics

Restoration performance is assessed using four complementary metrics:

- Peak Signal-to-Noise Ratio (PSNR)
- Structural Similarity Index Measure (SSIM)
- Learned Perceptual Image Patch Similarity (LPIPS)
- Deep Image Structure and Texture Similarity (DISTS)

PSNR and SSIM are computed on 8-bit grayscale images without border cropping. LPIPS and DISTS use three-channel representations with metric-specific preprocessing.

Higher PSNR and SSIM values and lower LPIPS and DISTS values indicate better restoration performance.

## 10. Quantitative Results

The following results correspond to the proposed configurations trained using seed 123.

| Task | Test Images | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ |
|---|---:|---:|---:|---:|---:|
| Super-resolution | 1110 | 31.7671 | 0.9241 | 0.0621 | 0.0964 |
| Denoising | 444 | 34.6229 | 0.9294 | 0.0489 | 0.1203 |
| Deblurring | 444 | 33.4248 | 0.9533 | 0.0339 | 0.0877 |

The proposed framework achieves the best reconstruction fidelity and second-best perceptual performance among the evaluated super-resolution methods, while outperforming the evaluated competing methods across all four metrics for denoising and motion deblurring.

The corresponding test result files are available in the [Results/](Results/) directory.

## 11. Run-to-Run Variability

Three independent training runs were conducted using random seeds 123, 456, and 789 to investigate the stability of the proposed task-dependent configurations.

The results are summarized as mean ± standard deviation across the three independent runs.

| Task | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | DISTS ↓ |
|---|---|---|---|---|
| SR | 31.7564 ± 0.0198 | 0.9240 ± 0.0002 | 0.0624 ± 0.0002 | 0.0963 ± 0.0002 |
| Denoising | 34.6095 ± 0.0254 | 0.9295 ± 0.0001 | 0.0487 ± 0.0002 | 0.1198 ± 0.0006 |
| Deblurring | 33.2967 ± 0.1239 | 0.9530 ± 0.0003 | 0.0343 ± 0.0005 | 0.0879 ± 0.0008 |

The results indicate limited performance variability across independent training runs under the investigated experimental conditions.

## 12. Computational Efficiency

Computational efficiency was evaluated in terms of trainable generator parameters and inference time per image.

| Task | Trainable Parameters (M) | Inference Time (ms/image) |
|---|---:|---:|
| Super-resolution | 16.036 | 132.818 ± 0.471 |
| Denoising | 11.422 | 708.501 ± 2.940 |
| Deblurring | 15.429 | 1369.724 ± 4.245 |

All measurements were conducted using:

- NVIDIA GeForce RTX 5070 Ti Laptop GPU
- FP32 precision
- Batch size of one
- 20 warm-up forward passes
- Three independent timing trials
- 100 forward passes per trial
- CUDA synchronization

Inference time is reported as the mean ± standard deviation of the three trial means.

The input resolution was 88 × 88 for super-resolution and 352 × 352 for denoising and motion deblurring.

### Computational Complexity Notebook

The computational analysis can be performed using `Model_Complexity.ipynb`.

Configure the restoration task, experiment name, and checkpoint path according to the extracted or trained model:

```python
TASK = "SR"
EXPERIMENT_NAME = "saved_experiment_name"

CHECKPOINT_PATH = "path/to/best_generator.pt"
```

Configure the output directory as required before executing the computational measurement cells.

Detailed computational measurements are available in [Complexity_Results/](Complexity_Results/).

| File | Description |
|---|---|
| all_tasks_complexity_summary.csv | Consolidated computational measurements across the evaluated architectural configurations and restoration tasks |
| publication_complexity_table.csv | Formatted computational efficiency results corresponding to the manuscript |

Task-specific subdirectories contain detailed computational measurements.

The pretrained checkpoints provided in the release correspond to the proposed models. Recomputing the complete architectural ablation analysis requires the corresponding ablation checkpoints or retraining the respective configurations.

## 13. Reproducibility

The repository provides the following resources to support experimental reproducibility:

- Unified model implementation
- Automatic and manual architectural configuration
- Training and evaluation procedures
- Dataset preparation instructions
- Experimental package versions
- Pretrained generator checkpoints
- Quantitative test results
- Computational efficiency measurements

Exact numerical reproduction may depend on dataset partitions, slice selection, degradation generation, software compatibility, hardware characteristics, and numerical execution settings.



## 14. Citation

If you use this implementation, pretrained models, or experimental results in your research, please cite the accompanying manuscript:

Sudad Najim Abed and Waleed Ameen Mahmoud Al-Jawher.

**Beyond Fixed Architectures: A Unified Task-Configurable Multiwavelet Framework for CT Image Restoration.**

