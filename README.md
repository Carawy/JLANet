# JLANet

JLANet for line segment detection on Wireframe and YorkUrban. The final model uses SE gating at the low-resolution skip and Junction-Line Attention (JLA) at the two higher-resolution skips, with Strip Pooling, ASPP, CBAM, and Boundary Enhancement.

## Installation

Use a Python environment with a CUDA-enabled PyTorch installation. Training also requires the CUDA toolkit (NVCC) and a compatible C++ compiler to build the target-generation extension.

```bash
pip install -r requirements.txt
pip install -e .
```

Run the following commands from the repository root.

## Data and weights

Prepare the images and HAWP-format JSON annotations using this layout:

```text
data/
├── wireframe/
│   ├── images/
│   ├── train.json
│   └── test.json
└── york/
    ├── images/
    └── test.json
```

Place the pretrained SuperPoint weights at `hawp/fsl/point_model/point_model.pth`. This file is required when constructing the model for both training and inference. Datasets and model weights are not included in this repository.

## Training

Enable the CUDA extension before starting training:

```bash
export HAWP_BUILD_CUDA_EXT=1
python -m hawp.fsl.train configs/jlanet.yaml --logdir outputs --run-dir outputs/jlanet --seed 42
```

In PowerShell, use `$env:HAWP_BUILD_CUDA_EXT = "1"` instead of `export`.

The default configuration uses 512 × 512 inputs, batch size 6, and 40 epochs, with deep supervision disabled. It trains on Wireframe. Checkpoints and logs are saved to `outputs/jlanet/`.

## Inference

With a trained JLANet checkpoint:

```bash
python -m hawp.fsl.predict configs/jlanet.yaml path/to/image.jpg --ckpt outputs/jlanet/model_best.pth
```

Predictions are saved as `hawp.json` in the checkpoint directory.

## Evaluation

```bash
python -m hawp.fsl.benchmark configs/jlanet.yaml --ckpt outputs/jlanet/model_best.pth --dataset wireframe
python -m hawp.fsl.benchmark configs/jlanet.yaml --ckpt outputs/jlanet/model_best.pth --dataset york
```

The evaluator reports sAP and structural F-score at thresholds 5, 10, and 15.
