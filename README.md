# Building Crack Classification

**Collaborative academic project** · [Four-model notebook](notebooks/four_models.ipynb) · [Ibrahim’s FFNN guide](docs/FFNN.md) · [Test results](results/comparison.csv)

Our team compared four PyTorch classifiers on a common split of 96,092 building images. We tested whether a compact representation of grayscale pixels could detect cracks as reliably as models that learn from rows or local image features. The models assign an image-level label. They do not locate a crack, measure its width or establish structural safety.

[Results](#four-model-comparison) · [Ibrahim’s FFNN](#feedforward-neural-network) · [Other models](#other-models) · [Run guide](#run-guide) · [Technical deep dive](docs/FFNN.md)

## Team and individual contributions

**Ibrahim Sherif** contributed data preprocessing, Incremental PCA feature extraction, the feedforward neural network and model evaluation. The **academic project team** shares credit for the complete comparison, including the LSTM, CNN and ResNet18 experiments.

## Four-model comparison

**ResNet18 led this run**, with 95.34% test accuracy and 87.25% recall on cracked images. The FFNN identified 3,041 of 4,273 cracks from just 64 input features. The LSTM illustrates why accuracy alone is a poor guide to performance on the minority class.

![Accuracy and cracked recall on a common zero-to-one-hundred percent scale for all four models](docs/assets/comparison.svg)

*Green shows the fraction of all images classified correctly. Gold shows the fraction of actual cracks detected. The gap is especially large for the row-sequence model.*

| Model | Accuracy | Balanced accuracy | Macro F1 | Cracked recall | Missed cracks |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet18 | 95.34% | 93.00% | 0.9424 | 87.25% | 545 |
| CNN | 93.60% | 91.12% | 0.9214 | 85.02% | 640 |
| **FFNN + Incremental PCA** | **88.10%** | **83.20%** | **0.8492** | **71.17%** | **1,232** |
| LSTM | 67.17% | 49.29% | 0.4442 | 5.38% | 4,043 |

![Four test confusion matrices with actual classes in rows and predictions in columns](docs/assets/matrix-team.png)

*The top-right cell counts missed cracks. The bottom-left cell counts false alarms. [Open the original matrices](docs/assets/matrix-team.png) or inspect the [split metrics](results/comparison.csv) and [epoch logs](results/epochs.csv).*

All results above come from the [four-model notebook](notebooks/four_models.ipynb). Each model used its highest-validation-accuracy checkpoint, with a separate selection step for ResNet18 fine-tuning. Resolution, pretraining, loss weighting and training budgets differ. This comparison measures the complete configurations and cannot isolate the effect of architecture alone.

## Data and evaluation protocol

The dataset uses **Cracked = 0** and **Non Cracked = 1**. Cracked is the positive class for recall. The preparation notebook checks image readability, then stratifies with seed 42, reserving 30% and dividing that portion equally between validation and test.

| Split | Cracked | Non Cracked | Total |
| --- | ---: | ---: | ---: |
| Training | 19,939 | 47,325 | 67,264 |
| Validation | 4,272 | 10,142 | 14,414 |
| Test | 4,273 | 10,141 | 14,414 |

The comparison checks file existence and disjoint relative paths. Different photographs of the same building may still cross splits. A classifier predicting Non Cracked for every test image would reach 70.36% accuracy while missing every crack.

## Feedforward neural network

**Ibrahim Sherif’s contribution** · [Detailed FFNN engineering notes](docs/FFNN.md)

The FFNN tests whether an inexpensive dense classifier can extract a useful signal from a compact representation. Flattening a 128 × 128 image yields 16,384 numbers. Connecting those directly to 512 units would require 8,388,608 input weights. Projecting to 64 features reduces that layer to 32,768 weights before biases. The PCA projection itself has a storage and computation cost.

![Image preprocessing, train-only Incremental PCA, three hidden blocks and a two-logit output](docs/assets/architecture.svg)

*Each hidden layer uses a linear transformation, ReLU and 30% dropout. The full classifier has 197,762 trainable parameters, excluding the fixed PCA transform.*

### Preprocessing and feature extraction

1. Resize to 128 × 128, convert to grayscale, scale intensities to [0, 1] and normalize with mean and standard deviation 0.5.
2. Flatten each image and call `IncrementalPCA.partial_fit` on the first 78 training batches of 256 images. The 19,968-image fit retained **80.3% of variance** in the 64 components.
3. Project all three splits with the same fitted basis. Estimate each feature’s mean and standard deviation from all training projections. Reuse these statistics for validation and test.
4. Shuffle the training features in batches of 64. The actual PCA path uses deterministic images, even though the generic image loader supports flips.

### Learning and checkpoint selection

The forward pass maps 64 inputs through **512 → 256 → 128 → 2**. The output layer produces two logits. Weighted cross-entropy gives the less common cracked class a weight of 1.687 and the other class 0.711. Backpropagation updates the dense layers through Adam, starting at 0.001 with no weight decay. A cosine schedule reduces the learning rate over 15 epochs.

![FFNN training and validation accuracy over 15 epochs in the shared comparison](docs/assets/ipca-training.png)

*Validation accuracy peaked at epoch 10. Training continued through epoch 15, but the notebook restored epoch 10 for evaluation.*

The FFNN selected from the [validation history](results/epochs.csv) reached **88.46% validation accuracy** and **88.10% test accuracy**. It produced 483 false alarms and missed 1,232 cracked images. The compressed representation removes explicit spatial structure, so a small crack may contribute little to the highest-variance directions. A future experiment could test local patch features while holding the split and training schedule fixed.

### Interpreting the errors

Of the 3,524 images the FFNN flagged, 3,041 were actually cracked. That gives **86.29% precision**. By contrast, 1,232 of the 4,273 real cracks were missed. A reviewer who only sees flagged images would never see those failures. The model is strongest on the non-cracked class, correctly rejecting 9,658 of 10,141 images.

The [FFNN guide](docs/FFNN.md#5-error-analysis) uses the confusion matrices to trace the precision–recall trade-off and explains how to choose a threshold on validation data. The classifier’s score is a useful ranking signal, but it has not been calibrated against independent buildings.

### A second FFNN experiment

The [standalone notebook](notebooks/ffnn_final.ipynb) uses randomized low-rank PCA on 20,000 sampled training images. Its **88.44%** test accuracy and **69.25%** cracked recall belong to a different run. The [technical guide](docs/FFNN.md) compares both pipelines and includes the standalone loss, PCA diagnostics, threshold analysis and confusion matrices.

## Other models

### LSTM · Reading images by row

A 64 × 64 grayscale image becomes a sequence of 64 row vectors. A single unidirectional LSTM with 64 hidden units accumulates context from top to bottom. The classifier applies dropout of 0.2 to the last output and maps it to two logits.

Adam used a learning rate of 0.001, batch size 128 and five epochs with weighted cross-entropy and no scheduler. Training included horizontal and vertical flips. The 33,410-parameter model is compact, but row order imposes a directional bias. It caught only 230 cracks, giving **5.38% recall** and **67.17% accuracy**. Its balanced accuracy fell below 50%.

### CNN · Learning local patterns

Four 3 × 3 convolutional blocks expand a 128 × 128 RGB input through 32, 64, 128 and 256 channels. Each applies batch normalization, ReLU and 2 × 2 max pooling. Global average pooling feeds a 128-unit ReLU layer, dropout of 0.3 and two logits.

Training used weighted cross-entropy, Adam at 0.001, weight decay 0.0001, batches of 32 and ten epochs. A validation-loss plateau scheduler used factor 0.5 and patience 2. Local filters can capture edges without external weights, though repeated pooling can suppress fine detail. The CNN reached **93.60% accuracy** and **85.02% cracked recall**.

### ResNet18 · Transfer learning

The model starts with torchvision’s ImageNet-1K V1 weights, residual blocks and a new two-output head. Skip connections carry earlier features through deeper layers. Both RGB models use ImageNet normalization, random training flips and rotations up to 15 degrees.

With 224 × 224 inputs, AdamW trained only the replacement head’s parameters for ten epochs at 0.001. The best head was restored, then `layer4` and the head were fine-tuned for five epochs at 0.0001. Both stages used batch size 32, weight decay 0.0001 and unweighted cross-entropy. Transfer learning yielded **95.34% accuracy** and **87.25% cracked recall**, at the cost of larger inputs and a pretrained-weight dependency. It still missed 545 cracks.

## Run guide

### Inspect results without training

Run this snippet in Python from the repository root. It reads the recorded test rows with the standard library. No model download or dataset is needed.

```python
import csv

with open("results/comparison.csv", encoding="utf-8") as stream:
    for row in csv.DictReader(stream):
        if row["split"] == "test":
            print(row["model"], f'{float(row["accuracy"]):.2%}',
                  f'{float(row["cracked_recall"]):.2%}')
```

### Reproduce an experiment

Use a fresh cloud notebook environment with compatible PyTorch and torchvision builds. Install the [direct dependencies](requirements.txt) with `python -m pip install -r requirements.txt`. The list is unpinned. The standalone and tuning notebooks assume Google Colab and mounted Drive storage.

1. Provide an authorized dataset privately. The default root is `/content/data/Bangunan Retak` with two folders named `Cracked` and `Non Cracked` and a `split.json` manifest. The manifest maps class names to integers and contains `train`, `val` and `test` lists of `[relative_path, label]` pairs.
2. To create a new split, run [data exploration](notebooks/data_exploration.ipynb) in a fresh working directory. Place its generated `split.json` under the dataset root. Filesystem enumeration can change ordering, so a regenerated split may differ from the original.
3. Review [four_models.ipynb](notebooks/four_models.ipynb) before execution. **Training is enabled by default.** Use an authorized cloud runtime for training. ResNet18 may download pretrained weights. The notebook writes checkpoints and `fresh_metrics.csv` under `crack_model_outputs/`. Skipping training still requires data for setup and a previous metrics file for the final reporting cells.
4. For the separate FFNN experiments, follow the [cache and checkpoint instructions](docs/FFNN.md#reproducing-the-standalone-run).

[Data loader helpers](data_prep.py) expose reusable PyTorch transforms. The comparison notebook defines its own model-specific loaders. [Tuning experiments](notebooks/ffnn_tuning.ipynb) cover optimizer, depth, regularization and feature choices.

## Release scope

The source release includes cleaned notebooks, preprocessing code, aggregate metrics and plots. Original images, manifests, saved weights, Drive contents and private execution logs are excluded. Published notebook outputs were cleared. The recorded figures and metrics are preserved separately. The release replaces machine-specific dataset paths and corrects a stray character in the split cell. No new training was performed for this release.

Future evaluations should group photographs by building or capture session, assess performance on independent sites and choose a validation operating point for the cost of missed cracks. This academic classifier cannot assess whether a building is safe.
