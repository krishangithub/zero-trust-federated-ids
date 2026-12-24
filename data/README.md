# Dataset Preparation

This project uses the UNSW-NB15 benchmark dataset.

## 1. Dataset source

The primary source is the official UNSW-NB15 dataset page:

https://research.unsw.edu.au/projects/unsw-nb15-dataset

The files used in the experiments were obtained from this Kaggle mirror:

https://www.kaggle.com/datasets/mrwellsdavid/unsw-nb15

The Kaggle page is a mirror, not the dataset's originating institution. Prefer the official UNSW source when it is accessible.

UNSW states that academic research use is permitted and that commercial use requires agreement from the dataset authors. Users must cite the dataset publications listed on the official page. Check the current terms before any commercial use or redistribution.

## 2. Required files

The preprocessing scripts expect the following files under `data/raw/unsw_nb15/verified/`:

```text
data/
└── raw/
    └── unsw_nb15/
        └── verified/
            ├── UNSW_NB15_training-set.csv
            └── UNSW_NB15_testing-set.csv
```

Expected record counts for the standard partition are:

| File | Expected records |
|---|---:|
| `UNSW_NB15_training-set.csv` | 175,341 |
| `UNSW_NB15_testing-set.csv` | 82,332 |

The official UNSW page documents these standard partition sizes.

## 3. Important filename check for the Kaggle mirror

In the downloaded Kaggle files used for this project, the contents did not match the filenames' apparent train/test roles:

- The downloaded file named `UNSW_NB15_training-set.csv` contained 82,332 records.
- The downloaded file named `UNSW_NB15_testing-set.csv` contained 175,341 records.

For this project, the verified copies were therefore mapped by record count:

| Downloaded Kaggle file | Verified destination |
|---|---|
| `UNSW_NB15_testing-set.csv` (175,341 records) | `verified/UNSW_NB15_training-set.csv` |
| `UNSW_NB15_training-set.csv` (82,332 records) | `verified/UNSW_NB15_testing-set.csv` |

This mapping describes the files used in this project. Do not assume that every mirror or download has the same naming issue.

**Always validate file contents and record counts before training. Do not rename files solely on the basis of their names.**

Run the validation script from the repository root:

```powershell
uv run python src/datasets/validate_unsw.py
```

## 4. Feature handling

The preprocessing pipeline uses:

- `label` as the binary target (normal = 0, attack = 1).
- `attack_cat` for attack-category analysis, not as a model input.
- `id` as a record identifier, not as a model input.
- The remaining numerical and categorical columns as model inputs.

The fitted preprocessing transformation is trained on the training subset only. Validation and test data are transformed using that fitted transformation.

## 5. Reproduce preprocessing

After placing the verified CSV files in the expected directory, run:

```powershell
uv run python src/datasets/preprocess_unsw.py
```

The script generates processed arrays under `data/processed/unsw_nb15/`. These generated data files are excluded from version control.

## 6. Dataset citation

At minimum, cite the original dataset paper:

Moustafa, N., and Slay, J. (2015). UNSW-NB15: A comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set). 2015 Military Communications and Information Systems Conference (MilCIS), pp. 1–6. https://doi.org/10.1109/MilCIS.2015.7348942

The official UNSW dataset page lists additional publications that should also be cited where required:

https://research.unsw.edu.au/projects/unsw-nb15-dataset

## 7. Redistribution

This repository does not redistribute the dataset. Users must obtain it from the official source or an authorised mirror and comply with the dataset's applicable terms.

The dataset's academic-use permission should not be interpreted as permission to redistribute the dataset or use it commercially.
