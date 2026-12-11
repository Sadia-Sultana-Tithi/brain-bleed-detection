# Intracranial Haemorrhage Detection on Head CT

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sadia-Sultana-Tithi/brain-bleed-detection/blob/main/brain_hemorrhage_detection.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0-ee4c2c) ![Data](https://img.shields.io/badge/data-RSNA%20ICH-green)

Intracranial haemorrhage (bleeding inside the skull) is a neurological emergency, and head CT is the first scan doctors order. This project trains a deep-learning model that reads each CT slice and predicts whether there is **any bleed** and which of the **five subtypes** are present: epidural, intraparenchymal, intraventricular, subarachnoid and subdural.

➡️ **[brain_hemorrhage_detection.ipynb](brain_hemorrhage_detection.ipynb)**: the full, executed analysis.

## Data

The data is the [RSNA Intracranial Hemorrhage Detection](https://www.kaggle.com/competitions/rsna-intracranial-hemorrhage-detection) dataset (Flanders et al., *Radiology: AI*, 2020): about 750 k expert-labelled slices from 19 k patients. The notebook streams the lossless 16-bit PNG version from the Hugging Face Hub ([`ianpan/rsna-intracranial-hemorrhage-16bit-png`](https://huggingface.co/datasets/ianpan/rsna-intracranial-hemorrhage-16bit-png)), so nothing has to be downloaded by hand. The CPU run uses the first 6 GB: **31,286 slices from 895 scans of 777 patients**, 14.3 % of them with haemorrhage.

## Method

| Step | Details |
|---|---|
| Pre-processing | pixels → Hounsfield units, then three CT windows stacked as RGB: brain (40/80), subdural (80/200) and bone (600/2800) |
| Split | **by patient**, 70 / 15 / 15 %, so no patient appears in more than one set |
| Training | balanced sampling (all bleed slices plus an equal number of normal slices per epoch), class-weighted multi-label BCE, AdamW with a one-cycle schedule, augmentation (rotation, scaling, shift, flip, crop) |
| Models | small custom CNN (baseline) vs ImageNet-pretrained **EfficientNet-B0** |
| Post-processing | slice probabilities averaged with the two neighbouring slices of the same scan |
| Evaluation | all 4,716 slices of 117 unseen patients: ROC-AUC per label, the RSNA weighted log loss, sensitivity/specificity at a threshold chosen on validation, scan-level AUC and patient-bootstrap CIs |

![CT windows](figures/ct_windows_subtypes.png)

## Results (test set, 117 unseen patients)

| Model | Weighted log loss | AUC any | Epidural | Intraparenchymal | Intraventricular | Subarachnoid | Subdural |
|---|---|---|---|---|---|---|---|
| Custom CNN | 0.374 | 0.845 | 0.660 | 0.878 | 0.919 | 0.721 | 0.875 |
| EfficientNet-B0 | 0.157 | 0.935 | 0.799 | 0.945 | 0.963 | 0.817 | 0.914 |
| **EfficientNet-B0 + slice smoothing** | **0.142** | **0.947** | **0.816** | **0.956** | **0.972** | **0.834** | **0.927** |

- AUC for *any haemorrhage* is **0.947** (95 % CI 0.929–0.964, patient bootstrap).
- At a screening threshold chosen on validation, the final model has **91.8 % sensitivity and 82.5 % specificity** per slice.
- **Scan level** (does this scan contain a bleed?): AUC **0.957**, with 1 of 56 bleeding scans missed.

![ROC, confusion matrix and scan scores](figures/test_roc_confusion_scan_scores.png)

### Where does the model look?

![Grad-CAM](figures/gradcam_subtypes.png)

Grad-CAM puts the hot spots on the blood itself for each subtype: the lens-shaped epidural collection, the parenchymal clot, the ventricular blood and the crescent-shaped subdural rim. It does not focus on the skull or the scanner table.

## Discussion

- **Transfer learning gives the largest improvement.** Replacing the from-scratch CNN with pretrained EfficientNet-B0 raises the AUC from 0.845 to 0.935 and halves the log loss.
- **Neighbouring slices add free context.** Bleeds span several adjacent slices, while isolated false positives do not. Averaging with neighbours therefore improves every label without retraining.
- **Subtype difficulty matches clinical intuition.** Compact intraventricular and intraparenchymal blood is easiest (AUC 0.96–0.97). Thin subarachnoid blood and rare epidural haematomas next to the bright skull are hardest (AUC 0.82–0.83).
- **Thresholds depend on the use case.** The slice threshold is tuned for high sensitivity, so precision is modest, and taking the maximum over a scan flags many normal scans. A scan-level triage tool would need its own threshold on scan scores.

## Limitations

- Only about 4 % of the RSNA data was used, and the model was trained for 4 epochs on a CPU.
- Input is 2D at 224 px, so there is no full 3D context.
- Epidural bleeds are rare (22 positive test slices), so their estimates are uncertain.
- The data is a single challenge dataset with no external validation.
- This is a research and portfolio project, **not a medical device**.

## How to run

**Colab:** click the badge, choose a GPU runtime, then *Run all*. With a GPU the notebook streams 20 GB (about 100 k slices) and trains for 8 epochs.

**Locally:**
```bash
git clone https://github.com/Sadia-Sultana-Tithi/brain-bleed-detection.git
cd brain-bleed-detection
pip install -r requirements.txt
jupyter notebook brain_hemorrhage_detection.ipynb
```
`MAX_GB` controls how much of the archive is streamed. `QUICK_RUN = True` runs a short smoke test.

## Repository structure

```
brain_hemorrhage_detection.ipynb   main notebook (executed, with outputs)
figures/                           figures used in this README
legacy/                            first TensorFlow version, kept for reference
requirements.txt
```

## References

- A. E. Flanders et al. *Construction of a Machine Learning Dataset through Collaboration: The RSNA 2019 Brain CT Hemorrhage Challenge.* Radiology: Artificial Intelligence 2(3), 2020.
- M. Tan, Q. Le. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML 2019.
- R. R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.

The RSNA data is used under the competition's terms for non-commercial research and education.
