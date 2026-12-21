# Dataset

:::writing{variant="document" id="62841"}
# Biology Diagram Dataset

## 1. Overview

This dataset contains **186 biological diagram images** collected for the BioDiagramAI project.

The images are organized into six biology categories. They will be used to develop and evaluate a system that analyzes student-drawn biological diagrams using computer vision and neuro-symbolic reasoning.

## 2. Dataset Summary

| Category | Number of Images |
|---|---:|
| Binary_Fission_and_Budding | 58 |
| Human_Organ_Systems | 21 |
| Mendelian_Genetics_Punnett_Square | 32 |
| Neuron_Anatomy_and_Synapse | 32 |
| Seed_Structure_Dicot | 25 |
| Stomatal_Apparatus | 18 |
| **Total** | **186** |

## 3. Folder Structure

The raw images are stored category-wise:

```text
dataset/
└── images/
    └── raw/
        ├── Binary_Fission_and_Budding/
        ├── Human_Organ_Systems/
        ├── Mendelian_Genetics_Punnett_Square/
        ├── Neuron_Anatomy_and_Synapse/
        ├── Seed_Structure_Dicot/
        └── Stomatal_Apparatus/
```

## 4. Dataset Usage

The dataset is intended for:

- Biological entity detection.
- Diagram component identification.
- Arrow and relationship detection.
- Optical character recognition (OCR).
- Scene graph construction.
- Biological diagram evaluation.

## 5. Dataset Limitations

- The current working dataset contains 186 images.
- The six categories have different image counts, resulting in class imbalance.
- The dataset covers only six biological diagram categories.
- Image annotations and train/validation/test splits are to be prepared separately.
- Performance on these categories does not guarantee generalization to other biological diagrams.

## 6. Data Organization Guidelines

- Preserve original images in `images/raw/`.
- Do not overwrite or modify original images during preprocessing.
- Store annotations separately in `annotations/`.
- Keep dataset split information in the `splits/` directory.
- Maintain consistent category names across the dataset and codebase.

## 7. Current Status

The raw dataset has been downloaded, organized into six category folders, and counted.

**Verified working image count: 186.**
:::