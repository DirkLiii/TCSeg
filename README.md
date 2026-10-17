# TCSeg

Official implementation of **Are We Overconfident in Models and Results for Semi-Supervised 3D Medical Image Segmentation?**

TCSeg is a semi-supervised 3D medical image segmentation framework that separates prediction confidence from uncertainty. Its reliability assessment collaborates across feature, probability, and image spaces to identify unreliable pseudo-labels and mitigate confirmation bias. The implementation also uses an EMA teacher and CutMix-based training.

The paper evaluates the method on the Left Atrium (LA), Pancreas CT, and BraTS 2019 datasets. This repository contains training and inference code; datasets and pretrained checkpoints are not included.

## Repository layout

```text
.
|-- codes/
|   |-- dataloaders/       # Dataset readers and augmentation
|   |-- networks/          # V-Net and TCSeg model
|   |-- utils/             # Losses, ramps, and patch-based validation
|   |-- train_TCSeg.py     # Training entry point
|   `-- test_3d.py         # Checkpoint evaluation
|-- train_sh.py            # Launcher for the six paper configurations
|-- data/                  # Place preprocessed datasets here (not included)
`-- checkpoints/           # Training outputs (created at runtime)
```

## Requirements

- Python 3
- PyTorch and a matching `torchvision` build
- CUDA-capable GPU (the current implementation uses CUDA directly)
- `numpy`, `scipy`, `h5py`, `medpy`, `scikit-image`, `tqdm`, and `nibabel`

Install PyTorch and `torchvision` following the instructions for your CUDA version, then install the other Python dependencies:

```bash
pip install numpy scipy h5py medpy scikit-image tqdm nibabel
```

## Dataset preparation

Download and preprocess each dataset separately. The code expects the following paths relative to the repository root:

```text
data/
|-- LA/
|   |-- train.list
|   |-- test.list
|   |-- 2018LA_Seg_Training Set/
|   |   `-- <case-id>/mri_norm2.h5
|   `-- 2018LA_Seg_Training Set_Dis/
|       `-- <case-id>/dis.npy
|-- Pancreas/
|   |-- train.list
|   |-- test.list
|   |-- Pancreas_h5/
|   |   `-- <case-id>_norm.h5
|   `-- Pancreas_h5_Dis/
|       `-- <case-id>_dis.npy
`-- BraTS2019/
    |-- train.txt
    |-- val.txt
    |-- test.txt
    |-- data/
    |   `-- <case-id>.h5
    `-- BraTS2019_h5_Dis/
        `-- <case-id>_dis.npy
```

The HDF5 volumes must contain `image` and `label` datasets. LA and Pancreas split lists contain one case ID per line. BraTS text files may contain additional comma-separated fields; the first field is used as the case ID.

For LA and Pancreas, the training code uses the first `labelnum` cases in the training split as labeled samples. The remaining cases in the configured training subset are treated as unlabeled. Ensure split files and the number of available training cases are consistent with the requested `labelnum`.

## Training

Run commands from the repository root. For example, to train on LA with 8 labeled cases:

```bash
python codes/train_TCSeg.py --dataset_name LA --labelnum 8 --seed 1111 --gpu 0
```

`train_test_sh.py` launches these six configurations sequentially. Training logs and checkpoints are written under `checkpoints/<dataset>_TCSeg_<seed>_<labelnum>_labeled/mine3d_v1/`. The default maximum training length is 20,000 iterations; use `--max_iteration` to change it.

## Evaluation

Run evaluation from the repository root. The default checkpoint path corresponds to the dataset, seed, and label count passed on the command line:

```bash
python codes/test_3d.py --dataset_name LA --labelnum 8 --seed 1111 --gpu 0
```

To evaluate a specific checkpoint file:

```bash
python codes/test_3d.py --gpu 0
```

The evaluator reports Dice, Jaccard, 95th-percentile Hausdorff distance, and average surface distance for both decoders and their averaged prediction. Results are appended to a performance text file in the checkpoint directory. Use `--detail 0` to suppress per-case reporting or `--nms 1` to retain the largest connected component.

## Citation

```bibtex
@InProceedings{pmlr-v306-li26et,
  title =     {Are We Overconfident in Models and Results for Semi-Supervised 3{D} Medical Image Segmentation?},
  author =    {Li, Jun and Qin, Ziwei},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  pages =     {69425--69439},
  year =      {2026},
  volume =    {306},
  series =    {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url =       {https://proceedings.mlr.press/v306/li26et.html}
}
```
