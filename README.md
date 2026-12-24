# Zero-Trust and Privacy-Preserving Federated Learning for Intrusion Detection

A research implementation of a zero-trust and privacy-preserving federated learning framework for network intrusion detection.

**Dataset:** UNSW-NB15
**Framework:** PyTorch
**Differential Privacy:** Opacus
**Federated Learning:** FedAvg
**Python:** 3.13

## 1. Research Overview

This project investigates the integration of zero-trust admission controls and privacy-preserving federated learning for intrusion detection.

The framework explores four complementary mechanisms:

1. Zero-trust admission controls for participating clients.
2. Federated learning using sample-count weighted aggregation.
3. Record-level differential privacy using DP-SGD.
4. Pairwise additive masking to simulate secure aggregation.

The implementation also investigates the effect of label-flipping attacks by authenticated malicious clients.

The experiments use four simulated federated clients. They run on a single CPU-based development environment.

## 2. Framework Architecture

The experimental framework consists of the following components:

- **Dataset processing:** Loads, validates, partitions, and preprocesses UNSW-NB15.
- **Centralised IDS:** Trains a baseline intrusion detection model.
- **Federated learning:** Implements conventional FedAvg.
- **Zero-trust admission:** Evaluates client identity, credentials, device posture, and authorisation.
- **Differential privacy:** Applies DP-SGD using Opacus.
- **Secure aggregation simulation:** Uses pairwise additive masks on weighted model updates.
- **Security experiments:** Evaluates label-flipping attacks and exploratory update screening.

All federated clients are simulated within one Python process.

## 3. Dataset

The experiments use the UNSW-NB15 intrusion detection dataset.

The official training and testing partitions are used.

| Partition | Records |
|---|---:|
| Training | 175,341 |
| Testing | 82,332 |

The official training partition is further divided into training and validation subsets.

| Subset | Records |
|---|---:|
| Training | 140,272 |
| Validation | 35,069 |
| Testing | 82,332 |

The preprocessing pipeline:

- Excludes record identifiers and target-derived columns from model inputs.
- Separates numerical and categorical features.
- Applies standardisation to numerical features.
- Applies one-hot encoding to categorical features.
- Fits preprocessing transformations using training data only.

The resulting feature representation contains 192 features.

The validation script checks the standard partition sizes and matching columns. Run it from the repository root before preprocessing:

```powershell
uv run python src/datasets/validate_unsw.py
```

The original dataset publication should be cited separately: Moustafa, N., and Slay, J. (2015), “UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set),” Military Communications and Information Systems Conference (MilCIS), IEEE. Consult the official dataset page for additional dataset publications and current terms.

Dataset files are not included in this repository. The primary source is the [official UNSW-NB15 dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset). The experiments used files obtained from a Kaggle mirror; the mirror is not the dataset's originating institution.

Place the verified files in `data/raw/unsw_nb15/verified/` with these exact names:

```text
data/raw/unsw_nb15/verified/
├── UNSW_NB15_training-set.csv   # 175,341 records
└── UNSW_NB15_testing-set.csv    # 82,332 records
```

A filename reversal was encountered in the Kaggle files used for this project: the downloaded file named `UNSW_NB15_testing-set.csv` contained 175,341 records, while the downloaded file named `UNSW_NB15_training-set.csv` contained 82,332 records. The verified copies were mapped by record count, not by the downloaded filenames. Do not assume that every mirror has the same issue. Always validate the file contents and record counts before training.

## 4. Federated Configuration

The main federated experiments use the following configuration.

| Parameter | Value |
|---|---:|
| Number of clients | 4 |
| Communication rounds | 20 |
| Local epochs per round | 2 |
| Batch size | 256 |
| Learning rate | 0.001 |
| Optimiser | Adam |
| Random seed | 42 |
| Aggregation | Sample-count weighted FedAvg |

Client datasets are partitioned using a Dirichlet distribution with alpha 0.5.

This creates non-IID client data distributions.

## 5. Model Architecture

The intrusion detection model is a feed-forward neural network.

```text
Input: 192 features
        |
Linear: 192 → 128
        |
ReLU
        |
Linear: 128 → 64
        |
ReLU
        |
Linear: 64 → 2
        |
Binary classification
```

The model predicts normal or attack traffic.

## 6. Experimental Components

### 6.1 Centralised Learning

A centralised model provides a baseline for evaluating federated learning performance.

### 6.2 Federated Averaging

FedAvg trains the model locally across four clients and aggregates their model updates.

### 6.3 Zero-Trust Admission

The admission controller evaluates:

- Client registration.
- Credential validity.
- Device registration and integrity.
- Patch compliance.
- Approved software status.
- Client authorisation.

Admission decisions are recorded in audit logs.

These checks are simulated. They do not represent integration with a production identity provider or hardware-backed device attestation.

### 6.4 Label-Flipping Attack

A poisoning experiment reverses the binary labels of client 2.

The client remains authenticated and passes the simulated admission checks.

This experiment evaluates the limitations of admission controls against malicious behaviour from an authenticated participant.

### 6.5 Differential Privacy

DP-SGD is implemented using Opacus.

| Parameter | Value |
|---|---:|
| Noise multiplier | 1.2 |
| Maximum gradient norm | 1.0 |
| Delta | 0.00001 |
| Accountant | RDP |
| Sampling | Poisson |
| Privacy accounting | Persistent per-client |

The maximum reported client epsilon is:

**ε = 4.2165, δ = 10⁻⁵**

This is a record-level DP-SGD implementation. It is not a client-level differential privacy guarantee.

The privacy accountant accumulates each client's local DP-SGD steps across communication rounds.

### 6.6 Secure Aggregation

The implementation demonstrates pairwise additive masking of sample-weighted model updates.

A cancellation self-test verifies that the aggregate masked update equals the sum of the unmasked updates.

The implementation is a single-process mechanics simulation.

It does not provide production cryptographic security. It lacks distributed secret management, authenticated key exchange, a cryptographically secure pseudorandom generator, and dropout recovery.

### 6.7 Integrated DP and Secure Aggregation

The integrated experiment combines:

- Simulated zero-trust admission.
- Record-level DP-SGD.
- Pairwise additive update masking.
- Sample-count weighted aggregation.

Opacus secure mode is disabled. Therefore, the implementation does not claim production cryptographic randomness.

### 6.8 Exploratory Client-Update Detectors

Two diagnostic approaches were evaluated against one label-flipping attack across five
partition seeds. Each evaluation contains 40 client-level observations.

| Detector | Accuracy | Precision | Recall | F1 | False-positive rate |
|---|---:|---:|---:|---:|---:|
| Cumulative-mean cosine detector | 82.50% | 41.67% | 100.00% | 58.82% | 20.00% |
| Roundwise median/MAD detector | 87.50% | 50.00% | 20.00% | 28.57% | 2.86% |

The cumulative-mean detector identified all five malicious client observations but
also raised seven false alarms. The roundwise MAD detector raised fewer false alarms
but identified only one of the five malicious client observations.

These results show different sensitivity and false-alarm trade-offs under the tested
scenario. They do not establish reliable Byzantine-client detection or generalisation
to other attacks, datasets, or client populations. The detectors are evaluated
separately; they do not reject updates or modify the FedAvg aggregation process.


## 7. Held-Out Test Results

The following results were obtained using the held-out UNSW-NB15 test partition containing 82,332 records.

| Model | Accuracy | Attack Precision | Attack Recall | Attack F1 | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Centralised | 88.64% | 85.78% | 95.15% | 90.22% | 88.34% | 97.61% |
| FedAvg | 88.53% | 85.65% | 95.11% | 90.13% | 88.22% | 97.60% |
| Zero-trust FedAvg | 88.53% | 85.65% | 95.11% | 90.13% | 88.22% | 97.60% |
| Secure Aggregation FedAvg | 88.58% | 85.70% | 95.14% | 90.17% | 88.27% | 97.61% |
| DP Zero-trust FedAvg | 81.53% | 75.08% | 99.48% | 85.57% | 79.96% | 95.71% |
| Integrated DP + Secure Aggregation | 81.53% | 75.08% | 99.48% | 85.57% | 79.96% | 95.71% |
| Label-flipped FedAvg | 66.13% | 96.45% | 39.95% | 56.50% | 64.38% | 79.25% |

The screened FedAvg experiment is exploratory and is excluded from the main comparison.

### Observations

- Conventional FedAvg achieved performance close to the centralised baseline.
- Simulated zero-trust admission did not change predictive performance because all legitimate clients passed admission.
- Label flipping by an authenticated client substantially degraded detection performance.
- Differential privacy increased attack recall but also increased false-positive rates.
- Pairwise masking did not materially change predictive performance in this simulation.

The DP experiments use unweighted cross-entropy loss, whereas the conventional FedAvg experiments use class-weighted loss. Therefore, their performance differences cannot be attributed solely to differential privacy.

The experiments use one random seed for the principal comparisons. The reported values should not be interpreted as statistical equivalence or generalisation across all network environments.

## 8. Repository Structure

```text
zero-trust-federated-ids/
├── configs/
├── data/
├── models/
├── results/
├── src/
│   ├── datasets/
│   ├── experiments/
│   ├── federated/
│   ├── models/
│   └── security/
├── README.md
├── .gitignore
├── pyproject.toml
└── uv.lock
```

Dataset files and trained model checkpoints are excluded from the public repository.

Experimental metrics, configurations, and relevant logs are retained where appropriate.

Automated unit tests for zero-trust admission are maintained within `src/security/`.

Separate exploratory evaluation scripts are available for the cumulative-mean and roundwise MAD client-update detectors.

## 9. Installation

Install Python 3.13 and uv.

Clone the repository:

```bash
git clone <repository-url>
cd zero-trust-federated-ids
```

Create and synchronise the environment:

```bash
uv sync
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

## 10. Reproducing Experiments

The repository does not include the UNSW-NB15 dataset, processed arrays, or trained model checkpoints. Obtain the official training and testing CSV files separately and place them in `data/raw/unsw_nb15/verified/` with the filenames expected by the validation script.

Run dataset validation:

```bash
uv run python src/datasets/validate_unsw.py
```

Run preprocessing:

```bash
uv run python src/datasets/preprocess_unsw.py
```

Partition the training data across the four simulated clients:

```bash
uv run python src/federated/partition_data.py
```

The following commands train the individual models. Run them after dataset validation, preprocessing, and client partitioning.

Train the centralised baseline:

```bash
uv run python src/models/centralized_model.py
```

Run conventional FedAvg:

```bash
uv run python src/federated/fedavg.py
```

Run zero-trust FedAvg:

```bash
uv run python src/federated/zero_trust_fedavg.py
```

Run the differential privacy experiment:

```bash
uv run python src/federated/dp_zero_trust_fedavg.py
```

Run the secure aggregation experiment:

```bash
uv run python src/federated/secure_aggregation_fedavg.py
```

Run the integrated DP and secure aggregation experiment:

```bash
uv run python src/federated/dp_secure_zero_trust_fedavg.py
```

Run the label-flipping experiment:

```bash
uv run python src/federated/poisoning_fedavg.py
```

### Zero-trust admission unit tests

Run the zero-trust admission unit tests:

```bash
uv run python -m unittest discover -s src/security -p "test_*.py" -v
```

### Client-update detector evaluation

The detector evaluations require the precomputed multi-seed diagnostic file `results/multiseed/all_client_diagnostics.csv`. This input is not generated by either detector-evaluation command shown below; prepare it using the project's multi-seed experiment workflow before running these evaluations.

Evaluate the cumulative-mean client-update detector:

```bash
uv run python src/experiments/evaluate_client_update_detector.py
```

Evaluate the roundwise median absolute deviation (MAD) detector:

```bash
uv run python src/experiments/evaluate_roundwise_mad_detector.py
```

These are exploratory diagnostic evaluations. They do not reject client updates or modify the FedAvg aggregation process.

### Held-out test evaluation

After the required model checkpoints and processed held-out test data have been generated, run:

```bash
uv run python src/experiments/evaluate_test_set.py
```

This script evaluates saved checkpoints on the held-out test partition. It does not train models or fit preprocessing transformations.

The commands above assume that the required dataset files, preprocessing artefacts, client partitions, diagnostic data, and model checkpoints are available locally. Training and evaluation scripts may overwrite their corresponding output files.

## 11. Limitations

The implementation has several limitations:

1. Federated clients are simulated on one machine.
2. Zero-trust checks use simulated identities and device-posture attributes.
3. Secure aggregation is an algebraic masking simulation, not a cryptographically secure distributed protocol.
4. Differential privacy uses Opacus with secure random number generation disabled.
5. The principal experiments use one random seed.
6. The primary evaluation uses UNSW-NB15.
7. The poisoning experiment evaluates a specific binary label-flipping attack.
8. The exploratory update-screening method is not established as a reliable Byzantine defence.
9. The experiments do not demonstrate deployment across independent cloud providers.

These limitations define the scope of the current research implementation.

## 12. Reproducibility and Research Use

The repository is intended to support inspection and reproduction of the reported experiments.

The dataset, preprocessing configuration, random seed, client partitioning, training configuration, and evaluation protocol should be retained when reproducing results.

Performance measurements depend on the execution environment and should not be interpreted as cloud deployment benchmarks.

## 13. Citation

A machine-readable `CITATION.cff` file is not currently included. When citing this research implementation, use the manuscript's final bibliographic details once publication information is available. Cite the UNSW-NB15 dataset separately using the original dataset publication and the references listed on the official dataset page.

## 14. Licence

No `LICENSE` file is currently included in this repository. Therefore, the repository does not currently declare an open-source licence, and users should not assume that reuse, modification, or redistribution is permitted. Contact the authors for permission before reusing the research code. Dataset use is governed separately by the UNSW-NB15 dataset terms; this repository does not redistribute the dataset.
