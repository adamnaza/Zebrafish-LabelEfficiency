# Zebrafish-LabelEfficiency

Code for the paper **"How Many Slices to Annotate? Label Efficiency and a Slice-Position Artifact in Deep Learning
Segmentation of Zebrafish Micro-CT"** (submitted).

We train a 3D nnU-Net on two zebrafish micro-CT scans and keep the manual labels on only some of the training slices:
every slice (100%), every 2nd (50%), every 4th (25%), every 10th (10%) or every 20th slice (5%). Each model is tested
on held-out slabs of the same fish, and we score the brain, the heart and each eye.

Main findings:

- With every second slice labeled, the brain and the heart keep about 99% of their full-label Dice score.
- The eyes need every slice, mostly because the models give an eye the label of the other eye.
- The sparse models fail on whole slices at fixed positions in the model input (the slice-position artifact).

## Repository layout

| Path | Content |
|---|---|
| `zebrafish_label_efficiency.ipynb` | The whole pipeline: data preparation, training, prediction, evaluation, figures and tables |
| `nnunet_trainers/` | The two custom nnU-Net trainers (main experiment and augmentation ablation) |
| `scripts/train.sh`, `scripts/predict.sh` | Run training and prediction in a terminal |
| `results/` | Saved scores. They rebuild every table and most figures without the data |
| `.env.example` | Template for your local paths |
| `requirements.txt` | Python packages and versions |

## Setup

1. Use Python 3.10. Training and prediction need an NVIDIA GPU with about 10 GB of memory.
2. Install PyTorch for your CUDA version from [pytorch.org](https://pytorch.org). We used torch 2.14.1 with CUDA 13.
3. Install the other packages:
   ```bash
   pip install -r requirements.txt
   ```
4. Copy the settings template and set your paths:
   ```bash
   cp .env.example .env
   ```

## Data

The scan and the manual annotations of Fish 1 are public in Mendeley Data
([doi:10.17632/7sf32csnmg.1](https://doi.org/10.17632/7sf32csnmg.1)). Fish 2 is not public and is available from the
authors upon request. The notebook expects this layout inside `DATA_DIR`:

```
Fish1/  KCA109_s1s2_sagittal_8bit_1.tiff  Brain.tiff  Heart.tiff  LeftEye.tiff  RightEye.tiff
Fish2/  KCA111_s1_sagittal_8bit.tif       Brain.tiff  Heart.tiff  Left Eye.tiff  Right Eye.tiff
```

Each mask is a TIFF stack with the same size as the scan. Inside the organ the mask is not zero.

## How to reproduce the results

### Option 1: from the saved scores (no data and no GPU)

Open `zebrafish_label_efficiency.ipynb`, keep every switch in section 0 off, and run all cells. Sections 6 to 10 read
the scores in `results/` and write the tables and figures to `OUTPUT_DIR`. Figures 2, 6, 7 and 9 of the paper show
image slices, so they need the data and the predictions.

### Option 2: the full pipeline

1. **Prepare the data.** In section 0 set `RUN_DATA_PREP = True` and run sections 0 to 3. This chooses the held-out
   slabs and writes the nnU-Net datasets into `WORK_DIR`. It needs about 25 GB of RAM and takes about 1 hour.
2. **Train the 10 models.** One model takes about 10-14 hours on one GPU.
   ```bash
   bash scripts/train.sh preprocess
   bash scripts/train.sh main D100 D050 D025 D010 D005
   bash scripts/train.sh ablation D100 D050 D025 D010 D005
   ```
3. **Predict the held-out slabs.**
   ```bash
   bash scripts/predict.sh main D100 D050 D025 D010 D005
   bash scripts/predict.sh ablation D100 D050 D025 D010 D005
   ```
4. **Evaluate.** In section 0 set `RUN_PREDICTION = True` (it adds the four predictions of the shift test and skips the
   ones that exist) and run the whole notebook. The scores in `results/` are written again, and the tables and figures
   go to `OUTPUT_DIR`.

You can also run steps 2 and 3 inside the notebook with `RUN_TRAINING = True` and `RUN_PREDICTION = True`.

## Outputs and the paper

| Paper | Notebook output in `OUTPUT_DIR` |
|---|---|
| Tables II, III, IV | `tables/table_dice.tex`, `table_iou.tex`, `table_retention.tex` |
| Table V | `tables/table_errors.tex` |
| Fig. 2 | `figures/data_preprocessing.pdf` |
| Fig. 4 | `figures/retention.pdf` |
| Fig. 5 | `figures/dice_vs_labelled_slices.pdf` |
| Figs. 6 and 7 | `figures/qualitative_fish1.pdf`, `figures/qualitative_fish2.pdf` |
| Fig. 8 | `figures/slice_position.pdf` |
| Fig. 9 | `figures/four_slices.pdf` |

Figs. 1 and 3 of the paper are diagrams, not results, so they are not in this repository.

## Saved scores in `results/`

| File | Content |
|---|---|
| `heldout_split.json` | Crop box, held-out slabs and training pieces of each fish (z slice numbers) |
| `labelled_slices.csv` | Labeled training slices that contain each organ, per density and fish |
| `slab_scores.csv` | Voxel counts (overlap, true, predicted) per experiment, density, fish and organ, and the side errors |
| `slice_counts.csv` | The same counts for every held-out slice, for the raw predictions and two post-processing steps |
| `dice_ci.csv` | Dice and retention with 95% block-bootstrap confidence intervals |
| `hd95.csv` | 95th-percentile Hausdorff distance in micrometers |
| `confusion_counts.csv` | Voxel confusion counts (true class x predicted class) |
| `shift_test.csv` | Brain Dice per slice of one slab, with the input moved by 0 to 3 slices |

## Citation

If you use this code, please cite the paper. The details are in `CITATION.cff`.

## Acknowledgment

We thank Keith Cheng's group at the Penn State College of Medicine for the micro-CT scans and the manual segmentations.
This work was supported in part by a seed grant from the Penn State Office of the Vice President for Commonwealth
Campuses and by the Office of the Director of the National Institutes of Health under award number R24OD037633.

## License

MIT. See `LICENSE`.
