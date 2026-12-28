# Blood cell classification with MobileNetV2

**Varsha S Rao** · Individual project · TensorFlow and Gradio

I trained a transfer learning model to classify a cropped image of a single peripheral blood cell. The original checkpoint classified **2,363 of 2,572 test images correctly (91.87%)** with **0.911 macro F1**. Its most common error was calling a monocyte an immature granulocyte.

[Colab notebook](experiment.ipynb) · [Training and evaluation](experiment.py) · [Local Gradio demo](app.py) · [Test metrics](metrics.json) · [Tests](test_experiment.py)

![Eight labeled single-cell crops, one per category](cell-gallery.png)

These eight test images come from Acevedo et al. (2020), distributed via Kaggle. See [image credits](#image-credits) for the sources and filenames. IG stands for immature granulocyte.

## Why the output mapping matters

The original data loader treated every subdirectory as a class. It assigned indices to 18 directories, including ten that were not cell labels. The first Gradio interface kept only the first eight scores and renormalized them. That dropped all four outputs for lymphocytes, monocytes, neutrophils and platelets.

I recovered the original class dictionary from Colab. The revised demo checks the winning index across all 18 outputs, reports an unmapped winner if necessary and shows the eight cell scores without renormalizing. None of the 2,572 test predictions had an unmapped winner.

| Cell label | Original index | Test images | Precision | Recall | F1 |
|:--|--:|--:|--:|--:|--:|
| Basophil | 1 | 184 | 85.57% | 93.48% | 0.894 |
| Eosinophil | 5 | 469 | 97.41% | 96.16% | 0.968 |
| Erythroblast | 6 | 234 | 92.77% | 93.16% | 0.930 |
| Immature granulocyte | 7 | 435 | 85.48% | 85.29% | 0.854 |
| Lymphocyte | 9 | 183 | 88.60% | 93.44% | 0.910 |
| Monocyte | 10 | 214 | 84.50% | 78.97% | 0.816 |
| Neutrophil | 11 | 500 | 94.35% | 93.60% | 0.940 |
| Platelet | 12 | 353 | 98.00% | 97.17% | 0.976 |

## What the model gets wrong

![Ten original training epochs and test confusion matrix](performance.svg)

Of 214 labeled monocytes, 29 were classified as immature granulocytes. The reverse happened 25 times. Those 54 cases account for **25.84% of all 209 errors**. For example, the model assigned 68.61% to immature granulocyte on `MO_258290.jpg`, a monocyte image. These are uncalibrated model scores.

| Evaluation set | Correct | Accuracy | Macro F1 |
|:--|--:|--:|--:|
| Original validation | 2,343 / 2,561 | 91.49% | 0.905 |
| Original test | 2,363 / 2,572 | 91.87% | 0.911 |
| Test with repeated pixels excluded | 2,357 / 2,566 | 91.86% | 0.910 |

The test results were computed from the saved Colab checkpoint. The [training history](colab_history.json) comes from the ten logged epochs. Re-evaluating the checkpoint reproduced the final validation accuracy to four decimal places.

## Dataset and checks

The [original PBC dataset](https://doi.org/10.17632/snkd93bnjr.1) contains 17,092 annotated images. I used the [Kaggle distribution](https://www.kaggle.com/datasets/unclesamulus/blood-cells-image-dataset) to reproduce the experiment. The notebook used an extracted archive in Drive and did not record the original download URL.

- Sorting filenames within each class, shuffling with seed 42 and assigning 70% / 15% / remainder reproduced the original 11,959 training, 2,561 validation and 2,572 test filenames across all 24 folders.
- One sampled file per class matched the original Drive copy byte for byte. The loader also verifies the SHA-256 digest of the downloaded archive.
- Hashing decoded RGB arrays identified 17 repeated images. Retaining each array once, with priority given to training, then validation, then test, leaves 11,949 / 2,560 / 2,566 images. The six test exclusions comprise two matches to training, three to validation and one repeat within test.
- These are image-level splits. Different images from the same donor may occur across partitions. The evaluation cannot establish performance on new patients or other imaging devices.

## Training

The Colab run used 224 × 224 RGB images, nearest-neighbor resizing and pixel scaling by 1/255. It applied horizontal flips and rotations up to 20° during training. A frozen ImageNet MobileNetV2 backbone feeds global average pooling, a 256-unit ReLU layer, 30% dropout and a softmax layer. Training used Adam, categorical cross-entropy, batches of 32 and ten epochs. The final training accuracy was 91.84%.

The new training path removes repeated pixels, uses eight outputs, sparse categorical cross-entropy and Keras augmentation layers. It keeps the original input scaling for continuity. Its metrics belong to a separate run. The results above apply only to the original checkpoint.

## Run locally

Use Python 3.12 and start from the project directory. Use `requirements.txt` for evaluation only or `requirements-demo.txt` for the full interface.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m unittest -v
python plot_results.py
```

The report tests and chart work without the private checkpoint. Integration tests require the archive and, for reference inference, the original weights. The [notebook](experiment.ipynb) includes the data loader, training, evaluation and plots.

### Train a new eight-class model

```bash
python experiment.py
python app.py
```

Training downloads the public archive and ImageNet weights. If the dataset download requires sign-in, place the original Kaggle ZIP at `data/blood.zip`. Results and weights are written to `runs/eight/`. Rerunning in the same folder replaces earlier outputs.

### Reproduce the original run

The original checkpoint is kept out of version control. If you have the archived Keras model, extract its `model.weights.h5` to `private/model.weights.h5`. The script verifies its digest before loading weights into the documented architecture.

```bash
python experiment.py --reference
python app.py --reference
```

The first command saves evaluation results to `runs/reference/`. The demo can run independently with the matching weights. Open the local Gradio address, upload one public JPEG or PNG and select **Classify cell**. Gradio shows the resized input, predicted label, eight scores and remaining score mass. Sharing is disabled. Use public, de-identified crops only because temporary files may be cached locally.

This educational classifier cannot count cells in a whole smear, determine whether a blood count is normal or diagnose disease.

## Image credits

Acevedo, A., Merino, A., Alférez, S., Molina, Á., Boldú, L. and Rodellar, J. (2020). [A dataset for microscopic peripheral blood cell images for development of automatic recognition systems](https://data.mendeley.com/datasets/snkd93bnjr/1). Mendeley Data, V1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The gallery uses [UncleSamulus’s Kaggle distribution](https://www.kaggle.com/datasets/unclesamulus/blood-cells-image-dataset). The resized and labeled gallery is shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

In reading order the files are `BA_279501.jpg`, `EO_98753.jpg`, `ERB_97746.jpg`, `PMY_578872.jpg`, `LY_284207.jpg`, `MO_238900.jpg`, `SNE_610263.jpg` and `PLATELET_274431.jpg`.
