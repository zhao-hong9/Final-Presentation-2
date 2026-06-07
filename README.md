# HybridSN Reproduction for Hyperspectral Image Classification

This repository contains a PyTorch reproduction of **HybridSN: Exploring 3-D--2-D CNN Feature Hierarchy for Hyperspectral Image Classification** on the Indian Pines hyperspectral image dataset.

The project was prepared for the CSIE 2103 Neural Networks final oral report at National Yunlin University of Science and Technology.

## Paper

**HybridSN: Exploring 3-D--2-D CNN Feature Hierarchy for Hyperspectral Image Classification**  
S. K. Roy, G. Krishna, S. R. Dubey, and B. B. Chaudhuri  
IEEE Geoscience and Remote Sensing Letters, 2020

HybridSN combines:

- 3-D CNN layers for joint spectral-spatial feature extraction.
- A 2-D CNN layer for higher-level spatial representation.
- Fully connected layers for final land-cover classification.

## Dataset

This implementation uses the **Indian Pines** hyperspectral dataset.

Expected files:

```text
CODE/
  Indian_pines_corrected.mat
  Indian_pines_gt.mat
```

The Indian Pines cube has 16 land-cover classes. In this project, the spectral dimension is reduced to 30 components before patch extraction.

## Method

The local implementation follows the core HybridSN pipeline:

```text
HSI cube
  -> PCA or MNF spectral reduction
  -> 25 x 25 x 30 image cubes
  -> 3-D CNN x 3
  -> reshape
  -> 2-D CNN
  -> fully connected classifier
  -> 16-class prediction
```

Two preprocessing variants are included:

- **HybridSN + PCA**
- **HybridSN + MNF**

## Results

| Method | OA | AA | Kappa |
|---|---:|---:|---:|
| HybridSN + PCA | 0.8281 | 0.8878 | 0.8079 |
| HybridSN + MNF | 0.9796 | 0.9741 | 0.9768 |
| Paper HybridSN | 0.9975 | 0.9971 | 0.9963 |

MNF performs much better than PCA in this local reproduction, suggesting that noise-aware spectral reduction is helpful for Indian Pines classification.

## Repository Structure

```text
.
├── CODE/
│   ├── MAIN.py
│   ├── MAIN 2.py
│   ├── MAIN_MNF.py
│   ├── Indian_pines_corrected.mat
│   ├── Indian_pines_gt.mat
│   ├── HybridSN_IndianPines.pth
│   ├── HybridSN_IndianPines_MNF.pth
│   ├── pca_outputs/
│   └── mnf_outputs/
├── TEX/
│   └── HybridSN_tex_*/
├── deliverables_metrics_*/
├── HybridSN_Final_Report_updated_metrics.pptx
├── HybridSN_Final_Report_updated_metrics.pdf
├── HybridSN_Final_Report_Speaker_Notes.md
└── README.md
```

## Main Files

| File | Description |
|---|---|
| `CODE/MAIN.py` | HybridSN with PCA preprocessing and evaluation |
| `CODE/MAIN 2.py` | PCA preprocessing and visualization version |
| `CODE/MAIN_MNF.py` | HybridSN with MNF preprocessing and evaluation |
| `CODE/pca_outputs/` | PCA component images, loading plots, and CSV files |
| `CODE/mnf_outputs/` | MNF component images, eigenvalue plots, and CSV files |
| `HybridSN_Final_Report_updated_metrics.pptx` | Final oral presentation slides |
| `HybridSN_Final_Report_updated_metrics.pdf` | PDF version of the presentation |
| `TEX/HybridSN_tex_*/` | LaTeX report source and figures |

## Environment

The code was written for Python with the following major packages:

```text
numpy
scipy
scikit-learn
matplotlib
torch
torchvision
spectral
```

Install dependencies with:

```bash
pip install numpy scipy scikit-learn matplotlib torch torchvision spectral
```

## How to Run

Run the PCA version:

```bash
cd CODE
python MAIN.py
```

Run the PCA visualization version:

```bash
cd CODE
python "MAIN 2.py"
```

Run the MNF version:

```bash
cd CODE
python MAIN_MNF.py
```

The scripts load existing `.pth` model weights when available. If the weight file is missing, the script trains the model and saves a new checkpoint.

## Notes for GitHub Upload

Before pushing to GitHub, consider excluding large or restricted files:

- The IEEE paper PDF may be copyrighted.
- `.mat` dataset files may be large.
- `.pth` model checkpoints may exceed GitHub size limits.
- Generated deliverable zip files may not be necessary for source-code sharing.

A suggested `.gitignore` could include:

```gitignore
*.pth
*.pdf
*.zip
__pycache__/
outputs/
deliverables_metrics_*/
```

If you want the repository to be fully reproducible, provide download instructions for the Indian Pines dataset instead of committing large data files.

## Citation

```bibtex
@article{roy2020hybridsn,
  title={HybridSN: Exploring 3-D--2-D CNN Feature Hierarchy for Hyperspectral Image Classification},
  author={Roy, Swalpa Kumar and Krishna, Gopal and Dubey, Shiv Ram and Chaudhuri, Bidyut B.},
  journal={IEEE Geoscience and Remote Sensing Letters},
  volume={17},
  number={2},
  pages={277--281},
  year={2020}
}
```

## Author

ZHAO HONG WEI  
M11417025@yuntech.edu.tw
