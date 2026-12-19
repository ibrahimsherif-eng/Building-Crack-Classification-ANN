# Feedforward neural network · Engineering notes

[Project overview](../README.md) · [Shared comparison](../notebooks/four_models.ipynb) · [Standalone FFNN](../notebooks/ffnn_final.ipynb) · [Tuning notebook](../notebooks/ffnn_tuning.ipynb)

**Ibrahim Sherif’s contribution** covers data preprocessing, Incremental PCA, feedforward classification and model evaluation within a collaborative four-model study.

## Which run produced which result?

Two experiments use the same hidden widths and different feature pipelines. Use the first row when comparing against the LSTM, CNN and ResNet18.

| Property | Shared comparison | Standalone FFNN |
| --- | --- | --- |
| PCA implementation | scikit-learn `IncrementalPCA` | PyTorch `pca_lowrank` |
| Fit sample | First 19,968 training images | 20,000 training images sampled with seed 42 |
| Variance retained by 64 components | 80.3% | 80.6% |
| Linear initialization | PyTorch layer defaults | Kaiming normal, zero biases |
| Best validation epoch | 10 of 15 | 15 of 15 |
| Validation accuracy | 88.46% | 88.84% |
| Test accuracy | 88.10% | 88.44% |
| Test balanced accuracy | 83.20% | 82.89% |
| Test macro F1 | 0.8492 | 0.8510 |
| Cracked recall | 71.17% | 69.25% |

The standalone run correctly classified 131 more non-cracked images but missed 82 additional cracks. That yields 49 more correct predictions overall. Several inputs to training changed, so the difference cannot be attributed to PCA implementation alone.

## 1. Preprocessing and Incremental PCA

The input is a single image, and the target is one of two mutually exclusive labels. Class index 0 is **Cracked**. Treating column 1 as the positive score would reverse the interpretation of the precision–recall curve.

### From pixels to a feature vector

The shared pipeline opens an RGB image, resizes it to 128 × 128, converts it to one grayscale channel and scales it to a floating-point tensor. For an intensity `u` from 0 to 255, normalization maps it to `2u/255 − 1`. Flattening leaves a vector with 16,384 entries.

```mermaid
flowchart TD
    A[Training split only] --> B[First 78 deterministic batches]
    B --> C[Incremental PCA fit]
    C --> D[Freeze pixel mean and 64 directions]
    E[All training images] --> F[Project training features]
    D --> F
    F --> G[Fit training feature mean and scale]
    H[Validation and test images] --> I[Project with frozen basis]
    D --> I
    G --> J[Standardize each split]
    F --> J
    I --> J
    J --> K[FFNN inputs]
```

*The fit subset determines the projection. All 67,264 training images contribute to the second standardization step. Neither validation nor test images contribute to either fit.*

Each `partial_fit` consumes a 256 × 16,384 matrix. At float32 precision this input block occupies 16 MiB before decomposition workspaces. A single dense float32 matrix for the entire training split would occupy about 4.11 GiB. Incremental fitting allows the code to stream bounded input blocks. It still stores a feature matrix after projection.

The notebook stops at 78 batches, or 19,968 images. The data loader does not shuffle during the fit. If the manifest is ordered by scene or class, the first batches could be unrepresentative. A stratified fitting sample is a useful follow-up.

### Projection and scaling

For a row vector `x`, let `m` be the fitted pixel mean and `V` the 16,384 × 64 matrix whose columns are principal directions. The calculations are

```text
raw scores       z = (x − m) V
model input      h = (z − μtrain) / (σtrain + 0.000001)
```

The second operation is elementwise. The small constant guards against division by zero. NumPy’s default standard deviation is used in the shared notebook. The standalone notebook uses PyTorch’s default standard deviation. Restore the statistics specific to each checkpoint.

The feature count shrinks by a factor of 256. This is a 99.61% reduction in coordinates. The 80.3% variance figure answers a separate question about variation retained within the fitting data. Neither figure measures the percentage of cracks preserved.

### Standalone PCA diagnostics

![Standalone cumulative variance curve reaching 80.6 percent at 64 components and the first twelve component maps](assets/pca.png)

*The standalone notebook centers a seeded sample, computes a rank-128 approximation with four power iterations and retains the first 64 directions. The colored panels visualize component loadings, not individual dataset photographs.*

A principal direction maximizes variation without using labels. Surface brightness or broad texture can dominate even when subtle local changes are more important to the classification task.

## 2. Network architecture and forward propagation

![Four affine layers with widths 512, 256, 128 and two outputs](assets/architecture.svg)

| Operation | Matrix dimensions, output × input | Biases | Parameters |
| --- | ---: | ---: | ---: |
| Hidden 1 | 512 × 64 | 512 | 33,280 |
| Hidden 2 | 256 × 512 | 256 | 131,328 |
| Hidden 3 | 128 × 256 | 128 | 32,896 |
| Output | 2 × 128 | 2 | 258 |
| **Total** | | | **197,762** |

For a batch of 64 examples, the first activation has shape `[64, 512]` and the final output has shape `[64, 2]`. The first axis is the batch dimension. Each hidden layer computes an affine transformation followed by ReLU and dropout.

```text
h₀ = standardized PCA features
aₗ = hₗ₋₁ Wₗᵀ + bₗ
hₗ = Dropout(ReLU(aₗ), p = 0.30)     for layers 1, 2 and 3
logits = h₃ W₄ᵀ + b₄
```

ReLU clips negative preactivations to zero. During training, dropout independently zeros activations with probability 0.30 and rescales survivors by 1/0.70. Evaluation disables dropout. The model has no batch-normalization layers. The final linear layer is unactivated because the loss consumes logits directly.

At inference, the comparison uses `argmax`. The standalone notebook applies softmax across the two logits and predicts Cracked when column 0 reaches 0.5. For two classes these decisions agree, including a tie resolved to the first index.

## 3. Loss, backpropagation and optimization

The training split contains 19,939 cracked and 47,325 non-cracked images. With uniform sampling, most examples in a typical batch come from the second class. The implementation uses class-weighted cross-entropy.

| Label | Index | Weight |
| --- | ---: | ---: |
| Cracked | 0 | 1.687 |
| Non Cracked | 1 | 0.711 |

For a minibatch with true labels `yᵢ` and softmax scores `pᵢ`, the default weighted mean is

```text
L = − sumᵢ [w(yᵢ) log pᵢ(yᵢ)] / sumᵢ w(yᵢ)
```

At equal true-class scores, a cracked example contributes about 2.37 times the numerator of a non-cracked example. This emphasizes costly minority-class errors during fitting. It does not guarantee high recall or calibrated probabilities.

### One training step

1. Compute logits and the scalar weighted loss. Clear gradients with `optimizer.zero_grad()`.
2. `loss.backward()` propagates the weighted difference between the softmax scores and the one-hot target through the output layer, stored dropout masks, ReLU gates and preceding linear layers.
3. Adam tracks moving averages of gradients and squared gradients, corrects initialization bias and updates each weight using its own adaptive scale. The PCA transform stays fixed.
4. After the training pass, validate with gradients and dropout disabled. Step the cosine scheduler once per epoch.

| Setting | Value | Purpose |
| --- | --- | --- |
| PCA dimensions | 64 | Limit input width while retaining dominant variation |
| Hidden widths | 512, 256, 128 | Expand the compact input and combine features progressively |
| Dropout | 0.30 after each ReLU | Regularize learned feature combinations |
| Batch size | 64 train, 256 validation | Control update frequency and validation throughput |
| Adam initial learning rate | 0.001 | Set the initial update scale |
| Weight decay | 0 | No additional parameter decay in the FFNN |
| Cosine schedule | `T_max=15`, minimum 0 | Reduce step sizes over the full run without restarts |
| Selection criterion | Highest validation accuracy | Select one state before test evaluation |

With `t` completed epochs the scheduled learning rate is `0.0005 × (1 + cos(πt/15))`. Epoch 1 uses 0.001. Epoch 15 uses about 0.0000109 because the final scheduler step happens after that epoch.

## 4. Validation and checkpoint selection

![Shared FFNN training and validation accuracy for all fifteen epochs](assets/ipca-training.png)

*Shared run. Validation peaked at epoch 10. The final logged training accuracy includes dropout and evolving weights. Re-evaluation of the restored checkpoint uses fixed weights and dropout disabled.*

The [comparison history](../results/epochs.csv) records epoch accuracy to four decimal places. The notebook saves the state only when validation accuracy strictly increases. A tie keeps the earlier epoch. It restores the best state for train, validation and test evaluation. The shared run saves the fitted PCA object and training statistics separately in `ffnn_preprocessing.pt`.

![Standalone FFNN accuracy, weighted cross-entropy and cosine learning rate across fifteen epochs](assets/training.png)

*Standalone run. The selected epoch was 15. Validation loss reached its lowest recorded value at epoch 8, so choosing by loss would have selected a different state. [Underlying values](../results/ffnn-epochs.csv).*

The standalone checkpoint combines model weights, pixel mean, PCA basis, feature mean and scale, configuration and history. Replacing just the neural network weights while retaining another run’s PCA basis would change the meaning of the input coordinates.

## 5. Error analysis

| Test decision | Shared Incremental PCA | Standalone low-rank PCA |
| --- | ---: | ---: |
| Correctly detected cracks | 3,041 | 2,959 |
| Missed cracks | 1,232 | 1,314 |
| False alarms | 483 | 352 |
| Correctly rejected non-cracked images | 9,658 | 9,789 |

With the shared model, cracked precision is `3,041 / 3,524 = 86.29%`. Recall is `3,041 / 4,273 = 71.17%`. Specificity is `9,658 / 10,141 = 95.24%`. Balanced accuracy averages recall and specificity, giving equal importance to the two classes. Macro F1 averages their individual F1 scores.

![Standalone confusion counts and row-normalized recall for training, validation and test](assets/confusion.png)

*Standalone model. The upper row displays counts. In the lower row, each true class sums to 100% apart from rounding. The test matrix shows 1,314 missed cracks.*

| Standalone metric | Training | Validation | Test |
| --- | ---: | ---: | ---: |
| Accuracy | 91.31% | 88.84% | 88.44% |
| Balanced accuracy | 86.45% | 83.59% | 82.89% |
| Macro F1 | 0.8883 | 0.8568 | 0.8510 |
| Cracked precision | 95.09% | 89.43% | 89.37% |
| Cracked recall | 74.53% | 70.69% | 69.25% |
| ROC-AUC | 0.9417 | 0.8980 | 0.8904 |
| Cracked average precision | 0.9140 | 0.8642 | 0.8580 |

![Standalone ROC and precision–recall curves alongside test scores by true class](assets/roc.png)

*The [standalone CSV](../results/ffnn-standalone.csv) calls the precision–recall statistic `pr_auc_cracked`. Its implementation uses `average_precision_score`. Test MCC was 0.7141 and log loss was 0.3406.*

![Validation threshold sweep showing precision increasing as cracked recall falls](assets/threshold.png)

*The validation sweep tested thresholds from 0.10 to 0.90 in steps of 0.025. The displayed macro-F1 optimum is about 0.52. All reported standalone test metrics use the original 0.50 threshold.*

### What remains uncertain

The [tuning notebook](../notebooks/ffnn_tuning.ipynb) reports mean five-fold accuracies of 88.37% for raw pixels, 88.97% for PCA-64 and 88.94% for PCA-128. The PCA basis and scaling were fitted once on the original training partition before folding the combined training and validation data. Some fold-held-out images therefore influenced preprocessing. These are exploratory results. Refit the entire transformation within each fold before relying on the differences.

The FFNN benefits from a small trainable classifier and a reusable projection. It loses explicit spatial locality and can miss low-variance defects. Priorities for further work are group-based splitting by building, a comparison of local patch descriptors against global PCA, and selecting a threshold against an explicit missed-crack budget on validation data.

## Reproducing the standalone run

1. Use a private Colab session and your own authorized image archive with the expected directory layout. Review the [setup instructions](../README.md#run-guide) and the Drive locations in both notebooks before executing cells.
2. Run the setup and cache section of [ffnn_tuning.ipynb](../notebooks/ffnn_tuning.ipynb). It reads grayscale images, resizes them with bilinear interpolation and stores unsigned 8-bit tensors with shape `[N, 1, 128, 128]`. It reuses an existing `crack_cache_128_gray.pt`, so verify the cache belongs to the intended split.
3. Run [ffnn_final.ipynb](../notebooks/ffnn_final.ipynb) against that trusted cache. It performs its own low-rank PCA fit and exports a checkpoint, metrics and plots to the configured output folder. Only load checkpoints you created or independently trust.
4. Compare split sizes, retained variance and the selected epoch before comparing scores. GPU kernels, library versions and input order can change the results. Keep the generated weights, original images and qualitative examples private.
