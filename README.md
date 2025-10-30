# ResNet versus VGG Segmentation: A Comparison of Transfer Learning

 Transfer learning-based semantic segmentation on the TGS Salt Identification Challenge dataset utilizing VGG16 and ResNet50 encoders.

 ---

 ## Overview of the Assignment

 In this study, two transfer learning strategies for semantic segmentation are implemented and compared:

 The first issue is the code review of the implementation of transfer learning. The second problem is to implement a segmentation model based on VGG16. The third problem is to train and compare VGG16 and ResNet50 models.

 ---

 ## Project Organization

```
resnet-vgg/
├── resnet-vgg.ipynb                              # Main assignment notebook
├── resnet-vgg.py                                 # Python script version
├── MEF_sprint20_03_models_pretrained_and_more.ipynb  # Reference notebook
├── README.md                                     # Documentation
├── requirements.txt                              # Dependencies
├── data/
│   └── raw/
│       ├── train/
│       │   ├── images/                          # 4,000 training images
│       │   └── masks/                           # 4,000 training masks
│       ├── test/
│       │   └── images/                          # 18,000 test images
│       └── train.csv                            # Training metadata
├── models/                                      # Excluded from git (large)
│   └── training_summary.txt                     # Results summary (kept if present)
├── plots/
│   ├── vgg_segmentation_training.png            # VGG training curves
│   └── vgg_vs_resnet_predictions.png            # Model comparison
└── results/
    └── resnet50_frozen_log.csv                  # Training logs
```

---

## Requirements

- Python 3.7-3.11 (3.13 not recommended due to TensorFlow compatibility)
- TensorFlow 1.14.x or 2.0-2.15
- Keras 2.2.x-2.3.x
- See `requirements.txt` for complete list

### Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Run Jupyter notebook
jupyter notebook resnet-vgg.ipynb
```

---
## Dataset

 TGS Salt Identification Challenge (Kaggle) is the source.

 4,000 training photos (101 x 101 RGB)
 4,000 grayscale 101x101 training masks
 18,000 test pictures
 RLE-encoded CSV mask metadata

 ---

## Architecture of the Model

 A U-Net architecture with pretrained encoders is used by both models:

 ### VGG16 Encoder: 16.26M (62.04 MB) total parameters
 1.55M (5.91 MB) of trainable parameters
 14.71M settings for the frozen encoder

 ### Total parameters for the ResNet50 Encoder:  Greater footprint; 5.11M trainable parameters; residual connections

 ### Decoder - Conv2D - Batch normalization for stability Upsampling by transposing layers; progressive channel reduction: 256 → 128 → 64 → 32 → 16; final output: 128×128×1 (binary segmentation mask)

 ---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Input size | 128×128×3 |
| Batch size | 8 |
| Epochs | 5 (demo) |
| Optimizer | Adam |
| Learning rate | 1e-5 |
| Gradient clipping | 1.0 |
| Loss function | Stable Binary Crossentropy |
| Train/Val split | 80/20 (3,200/800 samples) |

---

## Results

### Model Comparison

| Model | Validation Loss | Validation Accuracy | Trainable Params |
|-------|----------------|---------------------|------------------|
| VGG16 | -301.78 | 57.24% | 1.57M |
| ResNet50 | -31.67 | 5.51% | 5.11M |

**Winner:** VGG16 (+51.73% accuracy advantage)

### Training Curves

![VGG Training Performance](plots/vgg_segmentation_training.png)

*VGG16 model training and validation curves showing loss and accuracy over 5 epochs.*

### Prediction Comparison

![VGG vs ResNet Predictions](plots/vgg_vs_resnet_predictions.png)

*Side-by-side comparison of VGG16 and ResNet50 predictions on validation samples.*

---

## Usage

### Running the Notebook (Recommended)

```bash
jupyter notebook resnet-vgg.ipynb
```

The notebook contains all three problems:
- Cell 1-3: Problem 1 (Code Review)
- Cell 4-10: Problem 2 (VGG Implementation)
- Cell 11-17: Problem 3 (Model Comparison)

### Running the Python Script

**Note:** May encounter segmentation fault with Python 3.13.5 and TensorFlow 2.20.0. Use Jupyter notebook or downgrade Python version.

```bash
python resnet-vgg.py
```

---

## Implementation Highlights

### Transfer Learning Strategy

1. **Frozen Encoder Training**
   - Pretrained ImageNet weights (frozen)
   - Only decoder layers trainable
   - Faster convergence with stable features

2. **Batch Normalization**
   - Added after each upsampling layer
   - Improves training stability
   - Prevents gradient issues

3. **Stable Loss Function**
   - Clipped predictions to prevent NaN
   - Avoids log(0) errors
   - More robust training

### Data Processing

- Images normalized to [0, 1] range
- Masks normalized to [0, 1] range
- Explicit clipping to ensure valid ranges
- Resized to 128×128 for model input

---

## Key Files

**Notebooks:**
- `resnet-vgg.ipynb` - Main assignment with all problems solved
- `MEF_sprint20_03_models_pretrained_and_more.ipynb` - Reference implementation

**Models:**
- `models/vgg_latest.keras` - Trained VGG16 segmentation model
- `models/resnet_latest.keras` - Trained ResNet50 segmentation model

**Visualizations:**
- `plots/vgg_segmentation_training.png` - Training curves
- `plots/vgg_vs_resnet_predictions.png` - Prediction comparison

**Documentation:**
- `models/training_summary.txt` - Detailed training metrics

---

## Model Weights (Google Drive)

Use the folder URL below to download the learned weights rather than creating them locally, then place the files under `models/` with the precise names displayed.

- Folder: [Google Drive - Trained Models](https://drive.google.com/drive/folders/1wdE_3OXbDF0g4oclNDod3GD-6loosR_j?usp=drive_link)

Expected files after download:

```
models/
├── vgg_latest.keras
└── resnet_latest.keras
```

Ensure the filenames match exactly; the notebook and script load these paths.

## Troubleshooting

### Segmentation Fault (Python Script)

**Issue:** Script crashes with segmentation fault  
**Cause:** Python 3.13.5 + TensorFlow 2.20.0 compatibility issue  
**Solution:** Use Jupyter notebook or downgrade to Python 3.7-3.11

### Out of Memory

**Solution:** Reduce batch size in the notebook
```python
batch_size=4  # Instead of 8
```

### Missing Data

Ensure data structure matches:
```
data/raw/train/images/*.png
data/raw/train/masks/*.png
data/raw/test/images/*.png
```

---

## References

- [TGS Salt Identification Challenge](https://www.kaggle.com/c/tgs-salt-identification-challenge) - Dataset source
- [VGG16 Paper](https://arxiv.org/abs/1409.1556) - Very Deep Convolutional Networks
- [ResNet Paper](https://arxiv.org/abs/1512.03385) - Deep Residual Learning
- [U-Net Paper](https://arxiv.org/abs/1505.04597) - Segmentation architecture

---

## Assignment Completion

**Problem 1:** Code review and analysis - Complete  
**Problem 2:** VGG16 implementation - Complete  
**Problem 3:** Training and comparison - Complete

All models trained, evaluated, and results documented with visualizations.

---

## License

Educational assignment project. Dataset from Kaggle TGS Salt Identification Challenge.

---

**Last Updated:** October 30, 2025