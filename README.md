# U-Net: Semantic Segmentation of Satellite Imagery

A Python-based U-Net convolutional neural network for precise, pixel-level semantic segmentation of geographical data. This deep learning model is specifically designed to detect and extract landslides from satellite imagery with high accuracy.

The model is implemented in **PyTorch** and was developed during a three-month data science internship at On AiR (June to August 2025), as part of the Bachelor's degree in Mathematical Statistics and Computer Data Processing (SMID) at the University of Genoa. It segments landslides from **Sentinel-1 SAR (Synthetic Aperture Radar)** imagery, which, unlike optical images, works regardless of cloud cover and weather.

<!-- TODO: add a figure, e.g. pre-event | post-event | ground truth | prediction
![Example prediction](assets/example_prediction.png)
-->

## Results

Best model on the held-out test set (10% of the data):

| Precision | Recall | F1-score |
|-----------|--------|----------|
| 94.24% | 84.29% | **89.21%** |

*U-Net with 3 levels, trained for 375 epochs (validation F1: 85.77%).* <!-- TODO: confirm this run used the 9-channel input -->

### Comparison of configurations (250 epochs, test F1-score)

| Input channels | U-Net 3 levels | U-Net 4 levels | U-Net 5 levels |
|----------------|:--------------:|:--------------:|:--------------:|
| 3 | 65.91% | 59.17% | 58.05% |
| 5 | 73.86% | 72.89% | 58.41% |
| 9 | 83.82% | **86.73%** | 46.59% |

Full metrics for the 9-channel models:

| Model | Precision | Recall | F1 test | F1 train | F1 validation |
|-------|-----------|--------|---------|----------|---------------|
| U-Net 3 | 94.07% | 75.59% | 83.82% | 90.72% | 81.06% |
| U-Net 4 | 96.53% | 78.75% | 86.73% | 95.70% | 83.57% |
| U-Net 5 | 65.23% | 36.24% | 46.59% | 95.38% | 41.47% |

### Main findings

- **Data matters more than depth.** Adding input channels improved results consistently, while a deeper network did not guarantee better performance.
- **Overfitting in deeper models.** The 5-level network reaches over 95% F1 on training data but generalizes poorly.
- **The VV polarization is the most informative** for landslide detection; adding the VH polarization (9 channels) gave the best results.
- **Both pre- and post-event images are needed** to capture the terrain change, plus a morphological index (SLOPE) to help the model learn where landslides can occur.
- **BCEWithLogitsLoss outperformed Dice loss** in a like-for-like comparison.

## Task

Landslide detection is framed as **binary semantic segmentation**: for every pixel, the model predicts whether the terrain is landslide (1) or not (0). Automatic detection avoids slow manual mapping that requires specialist expertise.

## Dataset

Multi-source and multi-temporal landslide dataset on Zenodo, built on Sentinel-1 SAR satellite data:

> Guanting Liu, *Multi-source and Multi-temporal Dataset for Landslide Detection* [Data set], Zenodo, 2 June 2024. DOI: [10.5281/zenodo.11519933](https://doi.org/10.5281/zenodo.11519933)


The data is **not** included in this repository. It contains:

- **SAR features:** PolSAR components (alpha, entropy, anisotropy), interferometric coherence (COH), and VV / VH polarizations
- **Time phases:** PRE-3, PRE-2, PRE-1, co-event, POST-1, POST-2, POST-3
- **Morphological indices:** DEM and SLOPE
- **Ground truth:** expert-validated landslide maps
- Organized as raster patches with geographic and temporal metadata

### Data split

The train/validation/test partition provided with the dataset proved unreliable: models overfit heavily (a best-case gap of 58% between training and validation F1), and test F1 was consistently 15 to 20% *higher* than validation F1, suggesting test images that are too similar to the training ones. I therefore created a **random 70% / 20% / 10% split** (training / validation / test) with a **fixed seed**, so that every experiment uses identical sets.

## Model

The network follows the U-Net architecture with a mirrored encoder and decoder of **3 to 5 levels**.

- **CBR block:** Convolution → Batch Normalization → ReLU → Dropout
- **Encoder:** CBR blocks followed by max pooling, extracting features while reducing resolution
- **Decoder:** upsampling / transposed convolutions and CBR blocks, rebuilding a pixel-wise map
- **Skip connections** between encoder and decoder levels
- **Input:** 3, 5 or 9 SAR / morphological channels
- **Output:** a binary map of landslide vs. non-landslide terrain

<
### Input channel configurations

| Channels | Content |
|----------|---------|
| 3 | Pre- and post-event images (VV) |
| 5 | PRE-2, PRE-1, POST-1, POST-2 (VV) + SLOPE |
| 9 | As above, plus the VH polarization |


### Training configuration

| Parameter | Value |
|-----------|-------|
| Loss | `BCEWithLogitsLoss` (compared with Dice loss) |
| Optimizer | Adam |
| Learning rate | 0.001 (0.0001 was too slow and led to overfitting) |
| Batch size | 64 |
| Dropout | 20% to 40% |
| Epochs | 250 to 375 |

## Evaluation metrics

Landslide pixels are a small fraction of each image, so plain accuracy is misleading. Models are selected with the **F1-score**, the harmonic mean of precision and recall on the landslide class:

```
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 · Precision · Recall / (Precision + Recall)
```

F1 is high only if both precision and recall are acceptable.

## Repository structure

Main dependencies: Python 3, PyTorch, NumPy, pandas, scikit-learn, Matplotlib, Jupyter.
Other dependencies available in requirements.txt.

## Future work

- Add more SAR landslide data to improve generalization
- Add optical imagery (when weather permits) to learn complementary terrain features
- Report Intersection over Union (IoU) alongside F1
- Fine-tune or retrain Meta's SAM 2 on SAR data as an alternative to U-Net
- Train longer: validation F1 of the 3-level model was still improving at 375 epochs

## References

1. N. Prakash, A. Manconi, A. C. Mondini, *Rapid mapping of landslides using satellite SAR imagery: A progressive learning approach*, Applied Computing and Geosciences, 25:100224, 2025. [doi:10.1016/j.acags.2025.100224](https://doi.org/10.1016/j.acags.2025.100224)
2. G. Liu, *Multi-source and Multi-temporal Dataset for Landslide Detection*, Zenodo, 2024. [doi:10.5281/zenodo.11519933](https://doi.org/10.5281/zenodo.11519933)
3. A. Kaushal, A. K. Gupta, V. K. Sehgal, *A semantic segmentation framework with UNet-pyramid for landslide prediction using remote sensing data*, Scientific Reports, 14, 30071, 2024. [doi:10.1038/s41598-024-79266-6](https://doi.org/10.1038/s41598-024-79266-6)
4. A. Orynbaikyzy et al., *Landslide mapping with deep learning: the role of pre-/post-event SAR features and multi-sensor data fusion*, GIScience & Remote Sensing, 62(1):2502214, 2025. [doi:10.1080/15481603.2025.2502214](https://doi.org/10.1080/15481603.2025.2502214)
5. N. Ravi et al., *SAM 2: Segment Anything in Images and Videos*, arXiv:2408.00714, 2024. [doi:10.48550/arXiv.2408.00714](https://doi.org/10.48550/arXiv.2408.00714)
6. O. Ronneberger, P. Fischer, T. Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)

## Author

**Francesco Luigi Linimento**
[GitHub](https://github.com/FrancescoLi-gif) · [LinkedIn](https://www.linkedin.com/in/francesco-linimento)
