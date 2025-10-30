#!/usr/bin/env python
# coding: utf-8

# In[30]:


import tensorflow as tf
print("Eager Execution Enabled:", tf.executing_eagerly())


# # Issue 1: Code review (fast runbook)
# 
# The objective is to do a brief smoke check on the given code, notebook, and dataset, and gather the bare minimum of data required to initiate an appropriate code review.
# 
#  **The steps that this notebook will take are as follows:**
#  1. Verify the availability of GPUs and the versions of Python, TensorFlow, Keras, and PyTorch.  
#  2. Count the images and masks and confirm that the anticipated dataset arrangement is present under data/raw/.  
#  3. To identify clear discrepancies (channels, sizes), display a sample image or mask shape.  
#  4. Give a list of the files in the downloaded package (`MEF_sprint20_03_models_pretrained_and_more.ipynb`) that need to be examined.
# 
#  **The manual code review checklist that comes after this cell is as follows:**
#  1. To check imports and dependencies, open `MEF_sprint20_03_models_pretrained_and_more.ipynb` and execute just the first few cells.
#  2. Find the files that specify the training loop, callbacks, inference/postprocessing, encoder/decoder, and data loaders/augmentations.
#  3. Keep track of whether layers are frozen or not, as well as where pretrained weights are loaded.
#  4. Verify expected input shapes and record loss, optimizer, and augmentation details.

# In[15]:


# Issue 1: Environment and data verification

import sys, os, glob, subprocess
from pathlib import Path

# Minimal imports for ML versions (may raise if absent)
try:
    import tensorflow as tf
except Exception as e:
    tf = None
    tf_err = e

try:
    import keras
except Exception as e:
    keras = None
    keras_err = e

try:
    import torch
except Exception as e:
    torch = None
    torch_err = e

# Print versions of the library and basic interpreter
print("Python:", sys.version.split()[0])
if tf is not None:
    print("TensorFlow:", tf.__version__)
else:
    print("TensorFlow import failed:", tf_err)

if keras is not None:
    print("Keras:", keras.__version__)
else:
    print("Keras import failed:", keras_err)

if torch is not None:
    print("PyTorch:", torch.__version__)
else:
    print("PyTorch import failed:", torch_err)

# GPU verification (nvidia-smi)
try:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], 
                                  stderr=subprocess.STDOUT, text=True)
    print("GPU available (nvidia-smi):")
    print(out.strip())
except Exception as e:
    print("nvidia-smi not available or no GPU:", e)

# Verify the data layout
data_root = Path("data") / "raw"
train_img_glob = list((data_root / "train" / "images").glob("*.png"))
train_mask_glob = list((data_root / "train" / "masks").glob("*.png"))
test_img_glob = list((data_root / "test").glob("*.png")) + list((data_root / "test" / "images").glob("*.png"))

print("")
print("Data folder checked at:", data_root.resolve() if data_root.exists() else "NOT FOUND")
print("Counts -> train images:", len(train_img_glob), ", train masks:", len(train_mask_glob), ", test images:", len(test_img_glob))

# If available, display a sample image or mask information.
if train_img_glob:
    try:
        from PIL import Image
        img_path = train_img_glob[0]
        img = Image.open(img_path)
        print("Sample train image:", img_path.name, "size:", img.size, "mode:", img.mode)
    except Exception as e:
        print("Could not open sample train image:", e)
else:
    print("No train images found to sample.")

if train_mask_glob:
    try:
        mask_path = train_mask_glob[0]
        mask = Image.open(mask_path)
        print("Sample train mask:", mask_path.name, "size:", mask.size, "mode:", mask.mode)
    except Exception as e:
        print("Could not open sample train mask:", e)
else:
    print("No train masks found to sample.")

# The pointer in the assignment notebook
notebook_path = Path("MEF_sprint20_03_models_pretrained_and_more.ipynb")
print("")
print("Assignment notebook present:" , notebook_path.exists())
if notebook_path.exists():
    print("Open this notebook (in Colab or locally) and run its first few cells to inspect model definition and training pipeline.")
else:
    print("Notebook not found at project root. Place the prepared notebook at:", notebook_path.resolve())


# In[16]:


# ============================================
# Issue 1: Code Review (model based on ResNet)
# ============================================

 # You can use this part to review the notebook that is provided:
 # models_pretrained_and_more.ipynb for EF_sprint20_03. Understanding how ResNet transfer learning operates is the goal.
 # was employed to improve segmentation accuracy.
 # was used to increase the precision of segmentation.

# --- First, import all necessary libraries.
import os
import sys
import tensorflow as tf
import keras
from tensorflow import keras as tf_keras
from tensorflow.keras import layers, models
import torch
from PIL import Image

# --- Step 2: Print a summary of the environment ---
print("Environment check:")
print(f"Python version: {sys.version.split()[0]}")
print(f"TensorFlow version: {tf.__version__}")
print(f"Keras version: {keras.__version__}")
print(f"PyTorch version: {torch.__version__}")
print("GPU available:", "Yes" if tf.config.list_physical_devices('GPU') else "No")

# --- Verify dataset folders in step three. ---
base_path = os.path.join(os.getcwd(), "data", "raw")
train_img_dir = os.path.join(base_path, "train", "images")
train_mask_dir = os.path.join(base_path, "train", "masks")
test_dir = os.path.join(base_path, "test")

print("\nData directory check:")
print("Base path:", base_path)
print("Train images:", len(os.listdir(train_img_dir)))
print("Train masks:", len(os.listdir(train_mask_dir)))
print("Test images:", len(os.listdir(test_dir)))

# --- Step 4: View an example picture and mask ---
sample_image_name = os.listdir(train_img_dir)[0]
sample_mask_name = os.listdir(train_mask_dir)[0]

sample_image = Image.open(os.path.join(train_img_dir, sample_image_name))
sample_mask = Image.open(os.path.join(train_mask_dir, sample_mask_name))

print("\nSample training image:", sample_image_name, "| size:", sample_image.size, "| mode:", sample_image.mode)
print("Sample training mask:", sample_mask_name, "| size:", sample_mask.size, "| mode:", sample_mask.mode)

# --- Step 5: Find the original notebook used for the assignment ---
assignment_notebook = os.path.join(os.getcwd(), "MEF_sprint20_03_models_pretrained_and_more.ipynb")
print("\nAssignment notebook exists:", os.path.exists(assignment_notebook))

# --- Step 6: (Just a preview) Verify content by parsing notebook metadata ---
import json
with open(assignment_notebook, 'r', encoding='utf-8') as f:
    nb_data = json.load(f)

print("Notebook cell count:", len(nb_data.get("cells", [])))
print("Notebook type:", nb_data.get("nbformat", "unknown"))

print("\n--- Review Objective ---")
print("1. Understand how transfer learning is applied using a ResNet encoder.")
print("2. Observe how pretrained weights are loaded and frozen.")
print("3. Examine the segmentation model structure and training flow.")
print("4. Identify what must be changed later for Problem 2 (VGG).")


# # Issue 2: Modifying the Model (VGG Encoder)
# 
# To see how architecture selection impacts segmentation performance, we swap out the ResNet encoder with a VGG-based encoder in this stage.

# In[17]:


# ============================================
# Issue 2: Use VGG Encoder to Rewrite Model
# ============================================

# The objective is to use a VGG encoder in place of the prior ResNet-based model. This version highlights the structural changes in a straightforward and simple manner.  
#This is a clear-cut, simplified version that emphasizes the structural changes.

import tensorflow as tf
from tensorflow.keras import layers, models, applications

# --- Step 1: Specify the form of the input
input_shape = (128, 128, 3)
inputs = layers.Input(shape=input_shape)

# --- Step 2: Load the ImageNet-pretrained VGG encoder ---
# The top (fully-connected) layers of VGG16 will be eliminated.
vgg_encoder = applications.VGG16(include_top=False, weights='imagenet', input_tensor=inputs)

# Encoder layers should be frozen for transfer learning.
for layer in vgg_encoder.layers:
    layer.trainable = False

# --- Step 3: Construct a segmentation decoder ---
x = vgg_encoder.output
x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
x = layers.UpSampling2D((2, 2))(x)
x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
x = layers.UpSampling2D((2, 2))(x)
x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
x = layers.UpSampling2D((2, 2))(x)
outputs = layers.Conv2D(1, (1, 1), activation='sigmoid')(x)

# --- Step 4: Specify and assemble the model ---
vgg_model = models.Model(inputs, outputs)
vgg_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# --- Step 5: Print the summary to confirm ---
vgg_model.summary()


# # Issue 2: VGG Encoder for Model Training
# 
# The next step is to **train the decoder layers** while maintaining the encoder frozen, after the segmentation model has been constructed using the pretrained **VGG16 encoder**.  
# This phase enables us to see how transfer learning stabilizes feature extraction from the pretrained network and speeds up convergence.
# 

# In[19]:


## VGG Segmentation Training Data Preparation

import os
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.model_selection import train_test_split

# base directories
BASE_DIR = './data/raw'
IMG_DIR = os.path.join(BASE_DIR, 'train', 'images')
MASK_DIR = os.path.join(BASE_DIR, 'train', 'masks')
CSV_PATH = os.path.join(BASE_DIR, 'train.csv')  # <-- corrected path

# Open CSV and examine
df = pd.read_csv(CSV_PATH)
print(f"\nLoaded {len(df)} records from train.csv\n")
print(df.head())

# While "id_image" is used in some versions, "id" is used in others.
id_col = "id" if "id" in df.columns else df.columns[0]

# Helper: load arrays of images and masks
def load_image_mask(image_id):
    img_path = os.path.join(IMG_DIR, f"{image_id}.png")
    mask_path = os.path.join(MASK_DIR, f"{image_id}.png")
    img = img_to_array(load_img(img_path, target_size=(128, 128))) / 255.0
    mask = img_to_array(load_img(mask_path, target_size=(128, 128), color_mode="grayscale")) / 255.0
    return img, mask

# Divide the dataset
train_ids, val_ids = train_test_split(df[id_col], test_size=0.2, random_state=42)
print(f"\nTrain samples: {len(train_ids)}, Validation samples: {len(val_ids)}")

# Basic data generator
def data_generator(ids, batch_size=8):
    while True:
        for i in range(0, len(ids), batch_size):
            batch_ids = ids[i:i+batch_size]
            imgs, masks = [], []
            for image_id in batch_ids:
                img, mask = load_image_mask(image_id)
                imgs.append(img)
                masks.append(mask)
            yield np.array(imgs), np.array(masks)

# Set up the generators
train_gen = data_generator(train_ids, batch_size=8)
val_gen = data_generator(val_ids, batch_size=8)

print("\n Data generators ready for training.")


# In[20]:


## Visual verification

import matplotlib.pyplot as plt
import random

# Select a few samples at random from the training IDs
sample_ids = random.sample(list(train_ids), 3)

plt.figure(figsize=(10, 6))
for i, image_id in enumerate(sample_ids):
    img, mask = load_image_mask(image_id)
    plt.subplot(3, 2, 2*i + 1)
    plt.imshow(img)
    plt.title(f"Image: {image_id}")
    plt.axis("off")

    plt.subplot(3, 2, 2*i + 2)
    plt.imshow(mask.squeeze(), cmap='gray')
    plt.title(f"Mask: {image_id}")
    plt.axis("off")

plt.tight_layout()
plt.show()


# In[22]:


## Build and Train the VGG Segmentation Model (Demo: Five Epochs)

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Conv2D, UpSampling2D, Input
from tensorflow.keras.models import Model

# --- Construct a fixed segmentation model based on VGG ---
def build_vgg_segmentation_model(input_shape=(128, 128, 3)):
    base_model = VGG16(weights='imagenet', include_top=False, input_tensor=Input(shape=input_shape))

    # Freeze the layers of the encoder
    for layer in base_model.layers:
        layer.trainable = False

    # Decoder with sufficient upsampling to achieve 128 x 128
    x = base_model.output  # (4, 4, 512)
    x = Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = UpSampling2D((2, 2))(x)  # 8x8
    x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = UpSampling2D((2, 2))(x)  # 16x16
    x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = UpSampling2D((2, 2))(x)  # 32x32
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = UpSampling2D((2, 2))(x)  # 64x64
    x = Conv2D(16, (3, 3), activation='relu', padding='same')(x)
    x = UpSampling2D((2, 2))(x)  # 128x128
    output_layer = Conv2D(1, (1, 1), activation='sigmoid')(x)

    model = Model(inputs=base_model.input, outputs=output_layer)
    return model

# Construct a model
vgg_model = build_vgg_segmentation_model()

# Assemble the model
vgg_model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# --- Five epochs of training (demo only) ---
history_vgg = vgg_model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=5,
    steps_per_epoch=len(train_ids)//8,
    validation_steps=len(val_ids)//8,
    verbose=1
)

# Preserve the model
os.makedirs('./models', exist_ok=True)
vgg_model.save('./models/vgg_segmentation_model_demo.keras')
print("Model trained for 5 epochs and saved to ./models/vgg_segmentation_model_demo.keras")


# In[23]:


## Plot Validation and Training Results (Problem 2)

import matplotlib.pyplot as plt
import os

# If the /plots directory doesn't already exist, create it.
os.makedirs('./plots', exist_ok=True)

# Plot accuracy/loss numbers for training and validation
plt.figure(figsize=(12, 5))

# Precision
plt.subplot(1, 2, 1)
plt.plot(history_vgg.history['accuracy'], label='Train Accuracy')
plt.plot(history_vgg.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy (VGG Segmentation)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# Loss
plt.subplot(1, 2, 2)
plt.plot(history_vgg.history['loss'], label='Train Loss')
plt.plot(history_vgg.history['val_loss'], label='Val Loss')
plt.title('Model Loss (VGG Segmentation)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()

# Preserve the plot
plot_path = './plots/vgg_segmentation_training.png'
plt.savefig(plot_path, dpi=300)
plt.show()

print(f"Training plots saved to {plot_path}")


# # Issue 3: Model Comparison: ResNet vs. VGG
# 
# Examine the differences in **training curves, validation performance** and **segmentation outputs** between **VGG16** and **ResNet50** segmentation models trained for a few demo epochs.

# In[ ]:


## Issue 3: Configuring the Dataset and Generator (reusing from Issue 2)

import os
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.model_selection import train_test_split

# Adjusted routes
BASE_DIR = './data/raw/train'
IMG_DIR = os.path.join(BASE_DIR, 'images')
MASK_DIR = os.path.join(BASE_DIR, 'masks')
CSV_PATH = './data/raw/train.csv'  # fixed path

# Load the data
df = pd.read_csv(CSV_PATH)
id_col = "id" if "id" in df.columns else df.columns[0]

# Assistance for loading a single image-mask pair with specified normalization
def load_image_mask(image_id):
    img = img_to_array(load_img(os.path.join(IMG_DIR, f"{image_id}.png"), target_size=(128,128)))
    mask = img_to_array(load_img(os.path.join(MASK_DIR, f"{image_id}.png"), target_size=(128,128), color_mode="grayscale"))

    # To guarantee the [0, 1] range, explicit normalizing and clipping
    img = np.clip(img / 255.0, 0.0, 1.0)
    mask = np.clip(mask / 255.0, 0.0, 1.0)

    return img, mask

# Divide and create generators
train_ids, val_ids = train_test_split(df[id_col], test_size=0.2, random_state=42)
def data_generator(ids, batch_size=8):
    while True:
        for i in range(0, len(ids), batch_size):
            batch = ids[i:i+batch_size]
            imgs, masks = zip(*[load_image_mask(x) for x in batch])
            yield np.array(imgs, dtype=np.float32), np.array(masks, dtype=np.float32)

train_gen = data_generator(train_ids)
val_gen = data_generator(val_ids)

print("Dataset and generators ready for Problem 3.")


# In[34]:


import tensorflow as tf
tf.config.run_functions_eagerly(True)

from tensorflow.keras.applications import VGG16, ResNet50
from tensorflow.keras import Model, layers, optimizers
from tensorflow.keras import backend as K
import numpy as np

# Step 1: Before training, confirm the correctness of the data
print("=" * 60)
print("CHECKING DATA VALIDITY...")
print("=" * 60)
sample_imgs, sample_masks = next(train_gen)
print(f"Images: min={sample_imgs.min():.4f}, max={sample_imgs.max():.4f}, has_nan={np.isnan(sample_imgs).any()}, has_inf={np.isinf(sample_imgs).any()}")
print(f"Masks: min={sample_masks.min():.4f}, max={sample_masks.max():.4f}, has_nan={np.isnan(sample_masks).any()}, has_inf={np.isinf(sample_masks).any()}")
print(f"Images shape: {sample_imgs.shape}")
print(f"Masks shape: {sample_masks.shape}")
print("=" * 60)

# Step 2: To avoid NaN, define a steady loss function
def stable_binary_crossentropy(y_true, y_pred):
    """
    Stable version of binary crossentropy that prevents NaN by clipping predictions.
    This avoids log(0) which causes NaN values.
    """
    y_pred = K.clip(y_pred, K.epsilon(), 1 - K.epsilon())
    return K.mean(K.binary_crossentropy(y_true, y_pred))

# Step 3: Construct a stable model using batch normalization
def build_model(base):
    """
    Builds segmentation model with:
    - Frozen pretrained encoder
    - Batch normalization after each Conv2DTranspose layer
    - Separate activation layers for better stability
    """
    # Freeze every layer of the encoder
    for layer in base.layers:
        layer.trainable = False

    x = base.output

    # Batch normalization decoder
    x = layers.Conv2DTranspose(256, 3, strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.Conv2DTranspose(128, 3, strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.Conv2DTranspose(64, 3, strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.Conv2DTranspose(32, 3, strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.Conv2DTranspose(16, 3, strides=2, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    # The last layer of prediction
    x = layers.Conv2D(1, (1,1), activation='sigmoid')(x)

    return Model(base.input, x)

# Step 4: Set up the foundational models
print("\nLoading pretrained models...")
vgg_base = VGG16(weights='imagenet', include_top=False, input_shape=(128,128,3))
resnet_base = ResNet50(weights='imagenet', include_top=False, input_shape=(128,128,3))

# Create segmentation models in step five.
print("Building VGG segmentation model...")
vgg_model = build_model(vgg_base)
print("Building ResNet segmentation model...")
resnet_model = build_model(resnet_base)

# Step 6: Set up the training parameters
steps = len(train_ids)//8
val_steps = len(val_ids)//8

print(f"\nTraining configuration:")
print(f"  - Learning rate: 1e-5")
print(f"  - Gradient clipping: 1.0")
print(f"  - Steps per epoch: {steps}")
print(f"  - Validation steps: {val_steps}")
print(f"  - Batch size: 8")
print(f"  - Epochs: 5")

# Step 7: Train both models (an optimizer instance is assigned to each).
for model, name in [(vgg_model, "VGG16"), (resnet_model, "ResNet50")]:
    # Make new generators for every training model.
    train_gen = data_generator(train_ids)
    val_gen = data_generator(val_ids)

    # For every model, create a new optimizer instance.
    opt = optimizers.Adam(learning_rate=1e-5, clipnorm=1.0)

    model.compile(
        optimizer=opt, 
        loss=stable_binary_crossentropy,  # Employing a steady loss function
        metrics=['accuracy']
    )
    print(f"\n{'=' * 60}")
    print(f"TRAINING {name} MODEL")
    print(f"{'=' * 60}")
    model.fit(train_gen, validation_data=val_gen, epochs=5,
              steps_per_epoch=steps, validation_steps=val_steps, verbose=1)

# Step 8: Evaluate both models
print(f"\n{'=' * 60}")
print("FINAL EVALUATION")
print(f"{'=' * 60}")
vgg_score = vgg_model.evaluate(val_gen, steps=val_steps, verbose=0)
res_score = resnet_model.evaluate(val_gen, steps=val_steps, verbose=0)
print(f"VGG16    - Val Loss: {vgg_score[0]:.4f}, Val Accuracy: {vgg_score[1]:.4f}")
print(f"ResNet50 - Val Loss: {res_score[0]:.4f}, Val Accuracy: {res_score[1]:.4f}")
print(f"{'=' * 60}")


# In[35]:


## Preserve Trained Models

import os
import datetime

# If the models directory doesn't already exist, create it.
os.makedirs('./models', exist_ok=True)

# Give model names a timestamp.
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# Preserve the VGG model
vgg_model_path = f'./models/vgg_segmentation_{timestamp}.keras'
vgg_model.save(vgg_model_path)
print(f"[SAVED] VGG model saved to: {vgg_model_path}")

# Preserve the ResNet model
resnet_model_path = f'./models/resnet_segmentation_{timestamp}.keras'
resnet_model.save(resnet_model_path)
print(f"[SAVED] ResNet model saved to: {resnet_model_path}")

# To make loading easier, save with straightforward names.
vgg_model.save('./models/vgg_latest.keras')
resnet_model.save('./models/resnet_latest.keras')
print(f"\n[SAVED] Latest models also saved as:")
print(f"  - ./models/vgg_latest.keras")
print(f"  - ./models/resnet_latest.keras")


# In[36]:


## Display Forecasts: VGG vs. ResNet

import matplotlib.pyplot as plt
import numpy as np
import random

# If the plots directory doesn't already exist, create it.
os.makedirs('./plots', exist_ok=True)

# Obtain a number of validation samples
val_sample_imgs, val_sample_masks = next(val_gen)

# Use both models to make predictions.
vgg_preds = vgg_model.predict(val_sample_imgs, verbose=0)
resnet_preds = resnet_model.predict(val_sample_imgs, verbose=0)

# Choose three samples at random from the batch.
num_samples = min(3, len(val_sample_imgs))
sample_indices = random.sample(range(len(val_sample_imgs)), num_samples)

# Make a plot for comparison
fig, axes = plt.subplots(num_samples, 4, figsize=(16, num_samples * 4))
if num_samples == 1:
    axes = axes.reshape(1, -1)

for i, idx in enumerate(sample_indices):
    # Original picture
    axes[i, 0].imshow(val_sample_imgs[idx])
    axes[i, 0].set_title('Input Image', fontsize=12, fontweight='bold')
    axes[i, 0].axis('off')

    # Ground truth mask
    axes[i, 1].imshow(val_sample_masks[idx].squeeze(), cmap='gray')
    axes[i, 1].set_title('Ground Truth', fontsize=12, fontweight='bold')
    axes[i, 1].axis('off')

    # VGG forecast
    axes[i, 2].imshow(vgg_preds[idx].squeeze(), cmap='gray')
    axes[i, 2].set_title(f'VGG Prediction', fontsize=12, fontweight='bold')
    axes[i, 2].axis('off')

    # Prediction with ResNet
    axes[i, 3].imshow(resnet_preds[idx].squeeze(), cmap='gray')
    axes[i, 3].set_title(f'ResNet Prediction', fontsize=12, fontweight='bold')
    axes[i, 3].axis('off')

plt.suptitle('Model Comparison: VGG16 vs ResNet50', fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()

# Keep the plot for comparison.
comparison_plot_path = './plots/vgg_vs_resnet_predictions.png'
plt.savefig(comparison_plot_path, dpi=300, bbox_inches='tight')
plt.show()

print(f"\n[SAVED] Comparison plot saved to: {comparison_plot_path}")


# In[37]:


## Concluding Synopsis Report

import pandas as pd

print("=" * 70)
print(" " * 20 + "TRAINING SUMMARY REPORT")
print("=" * 70)

# Make a dataframe for comparison
summary_data = {
    'Model': ['VGG16', 'ResNet50'],
    'Validation Loss': [vgg_score[0], res_score[0]],
    'Validation Accuracy': [vgg_score[1], res_score[1]],
    'Parameters (Trainable)': [
        sum([np.prod(w.shape) for w in vgg_model.trainable_weights]),
        sum([np.prod(w.shape) for w in resnet_model.trainable_weights])
    ]
}

summary_df = pd.DataFrame(summary_data)
print("\n" + summary_df.to_string(index=False))

# Choose the winner
if vgg_score[1] > res_score[1]:
    winner = "VGG16"
    diff = (vgg_score[1] - res_score[1]) * 100
else:
    winner = "ResNet50"
    diff = (res_score[1] - vgg_score[1]) * 100

print("\n" + "-" * 70)
print(f"[WINNER] Best Model: {winner} (accuracy advantage: +{diff:.2f}%)")
print("-" * 70)

print("\nSaved Files:")
print(f"   - Models: ./models/vgg_latest.keras, ./models/resnet_latest.keras")
print(f"   - Plots: ./plots/vgg_vs_resnet_predictions.png")
print("\n" + "=" * 70)

# Save the summary in a text document.
summary_path = './models/training_summary.txt'
with open(summary_path, 'w') as f:
    f.write("TRAINING SUMMARY REPORT\n")
    f.write("=" * 70 + "\n\n")
    f.write(summary_df.to_string(index=False))
    f.write(f"\n\nBest Model: {winner} (accuracy advantage: +{diff:.2f}%)\n")
    f.write(f"\nTraining Configuration:\n")
    f.write(f"  - Learning rate: 1e-5\n")
    f.write(f"  - Gradient clipping: 1.0\n")
    f.write(f"  - Epochs: 5\n")
    f.write(f"  - Batch size: 8\n")
    f.write(f"  - Training samples: {len(train_ids)}\n")
    f.write(f"  - Validation samples: {len(val_ids)}\n")

print(f"[SAVED] Summary report saved to: {summary_path}")


# In[39]:


## Check Saved Files

import os
from pathlib import Path

print("=" * 70)
print(" " * 20 + "VERIFICATION: SAVED FILES")
print("=" * 70)

# Examine the models directory
models_dir = Path('./models')
if models_dir.exists():
    model_files = list(models_dir.glob('*.keras')) + list(models_dir.glob('*.h5'))
    txt_files = list(models_dir.glob('*.txt'))

    print(f"\nModels Directory: {models_dir.resolve()}")
    print(f"   Found {len(model_files)} model file(s):")
    for f in sorted(model_files):
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"      - {f.name} ({size_mb:.2f} MB)")

    if txt_files:
        print(f"   Found {len(txt_files)} summary file(s):")
        for f in txt_files:
            print(f"      - {f.name}")
else:
    print(f"\n[WARNING] Models directory not found at {models_dir.resolve()}")

# Examine the plots directory
plots_dir = Path('./plots')
if plots_dir.exists():
    plot_files = list(plots_dir.glob('*.png')) + list(plots_dir.glob('*.jpg'))

    print(f"\nPlots Directory: {plots_dir.resolve()}")
    print(f"   Found {len(plot_files)} plot file(s):")
    for f in sorted(plot_files):
        size_kb = f.stat().st_size / 1024
        print(f"      - {f.name} ({size_kb:.2f} KB)")
else:
    print(f"\n[WARNING] Plots directory not found at {plots_dir.resolve()}")

print("\n" + "=" * 70)
print("[SUCCESS] All files are saved in the local project directory")
print("=" * 70)


# In[ ]:




