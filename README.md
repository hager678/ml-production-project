ML Production Project

# ML Production Project

A breast cancer classifier built in two stages: first explored in a notebook, then refactored into a clean, reproducible Python application.

## Project goal

Practice production-style Python engineering: separation of responsibilities, configuration through environment variables, logging, exception handling, model serialization, and code-quality tooling. Model accuracy is not the focus.

## Dataset

[Breast Cancer Wisconsin (Diagnostic)](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html), bundled with scikit-learn: 569 samples, 30 numeric features, 2 classes (`0 = malignant`, `1 = benign`), no missing values.

## ML pipeline

```
Load data -> Inspect -> Stratified train/test split
-> Preprocess (StandardScaler) -> Fit model (Logistic Regression)
-> Evaluate -> Save pipeline (joblib) -> Reload -> Predict
```

The scaler and the classifier live inside one scikit-learn `Pipeline`. The scaler is fitted on the training data only, which prevents data leakage, and the exact same fitted object is saved and reloaded for prediction.

## Model choice

Logistic Regression: simple, fast, and a strong baseline for this dataset. No hyperparameter tuning (the assignment does not require it).

## Evaluation results

Test set of 114 samples (`TEST_SIZE=0.2`, `RANDOM_STATE=42`):


| Metric    | Value  |
| --------- | ------ |
| Accuracy  | 0.9825 |
| Precision | 0.9861 |
| Recall    | 0.9861 |
| F1        | 0.9861 |

Confusion matrix (rows = true, columns = predicted): `[[41, 1], [1, 71]]`

## Folder structure

```
ml-production-project/
|-- notebooks/01_exploration.ipynb   # experiments and validation record
|-- production_app/
|   |-- config.py          # settings from environment variables
|   |-- logging_config.py  # logging set up once
|   |-- data.py            # load dataset, train/test split
|   |-- preprocessing.py   # preprocessing steps
|   |-- training.py        # build and fit the pipeline
|   |-- evaluation.py      # classification metrics
|   |-- model_service.py   # save/load with joblib, predict
|   |-- main.py            # orchestrates the workflow
|   |-- schemas.py         # Pydantic request/response models
|   `-- api.py             # FastAPI endpoints
|-- models/                # saved model artifact (recreated by training)
|-- run.py                 # command-line entry point
|-- .env.example
|-- .pre-commit-config.yaml
|-- pyproject.toml
`-- uv.lock
```

## Setup and installation

### Prerequisites

* Git
* [uv](https://docs.astral.sh/uv/) (it also installs the Python version declared in `.python-version`)
* VS Code (recommended)

### Steps

```bash
git clone https://github.com/hager678/ml-production-project.git
cd ml-production-project

# Create the virtual environment and install exact locked dependencies
uv sync

# Create your local settings file
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env
```

### Configuration

All settings are read through `production_app/config.py` from `.env`:


| Variable       | Meaning                         | Default                             |
| -------------- | ------------------------------- | ----------------------------------- |
| `ENVIRONMENT`  | Environment name                | `development`                       |
| `MODEL_PATH`   | Where the model is saved/loaded | `models/breast_cancer_model.joblib` |
| `LOG_LEVEL`    | Logging level                   | `INFO`                              |
| `TEST_SIZE`    | Fraction used for testing       | `0.2`                               |
| `RANDOM_STATE` | Random seed                     | `42`                                |

## Running

```bash
# 1. Train, evaluate and save the pipeline to models/
uv run python run.py train

# 2. Predict with the saved pipeline (no retraining)
uv run python run.py predict

# Or predict with your own 30 comma-separated feature values
uv run python run.py predict --values "17.99,10.38,122.8,1001,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,25.38,17.33,184.6,2019,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189"
```

If you run `predict` before `train`, the app logs a clear error asking you to train first.

## Code quality

```bash
uv run pre-commit install          # run hooks automatically on each commit
uv run pre-commit run --all-files  # run all hooks manually
```

Hooks: whitespace/EOF/YAML checks, Ruff (lint), Black (format).

## Notebook

`notebooks/01_exploration.ipynb` is the experimentation record. Open it in VS Code and select the `.venv` kernel (created by `uv sync`).

## Assignment 02: serving the model with FastAPI

Added on top of Assignment 01: `production_app/schemas.py`, `production_app/api.py` and the `fastapi` and `uvicorn` dependencies. The dataset, pipeline and saved artifact are unchanged.

```
HTTP/JSON request -> FastAPI endpoint -> Pydantic validation
-> saved scikit-learn pipeline -> JSON response
```

The model is loaded once at startup. No training happens inside a request.

### Start and stop

```bash
uv sync
uv run python run.py train     # creates the saved artifact if it is missing
uv run uvicorn production_app.api:app
```

Open http://127.0.0.1:8000/docs for Swagger UI. Press `Ctrl+C` to stop.

### GET /health

* `200`: `{"status": "healthy", "model_loaded": true}`
* `503`: `{"status": "unhealthy", "model_loaded": false}`

### POST /predict

The body is one JSON object with all 30 features, named exactly as in the dataset (with spaces). The base names are `radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave points`, `symmetry` and `fractal dimension`, each as `mean X`, `X error` and `worst X`.

Rules: all values are finite numbers (strings are rejected) and `>= 0`; mean and worst radius, perimeter and area are `> 0`; extra fields are rejected.

Example request:

```json
{
  "mean radius": 17.99,
  "mean texture": 10.38,
  "mean perimeter": 122.8,
  "mean area": 1001.0,
  "mean smoothness": 0.1184,
  "mean compactness": 0.2776,
  "mean concavity": 0.3001,
  "mean concave points": 0.1471,
  "mean symmetry": 0.2419,
  "mean fractal dimension": 0.07871,
  "radius error": 1.095,
  "texture error": 0.9053,
  "perimeter error": 8.589,
  "area error": 153.4,
  "smoothness error": 0.006399,
  "compactness error": 0.04904,
  "concavity error": 0.05373,
  "concave points error": 0.01587,
  "symmetry error": 0.03003,
  "fractal dimension error": 0.006193,
  "worst radius": 25.38,
  "worst texture": 17.33,
  "worst perimeter": 184.6,
  "worst area": 2019.0,
  "worst smoothness": 0.1622,
  "worst compactness": 0.6656,
  "worst concavity": 0.7119,
  "worst concave points": 0.2654,
  "worst symmetry": 0.4601,
  "worst fractal dimension": 0.1189
}
```

Response (`200`):

```json
{"predicted_class": 0, "class_label": "malignant"}
```


| Status | When                                                                   |
| ------ | ---------------------------------------------------------------------- |
| `422`  | Missing or extra field, wrong type, out-of-range value, malformed JSON |
| `503`  | The model could not be loaded                                          |
| `500`  | Unexpected prediction failure (details are only in the server log)     |

### Troubleshooting

* `503`: run `uv run python run.py train`, check `MODEL_PATH`, then restart the server.
* Port already in use: add `--port 8001` to the start command.
* Python 3.15 not found: update uv, then run `uv sync` again.

# ML Production Project

A breast cancer classifier built in two stages: first explored in a notebook, then refactored into a clean, reproducible Python application.

## Project goal

Practice production-style Python engineering: separation of responsibilities, configuration through environment variables, logging, exception handling, model serialization, and code-quality tooling. Model accuracy is not the focus.

## Dataset

[Breast Cancer Wisconsin (Diagnostic)](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html), bundled with scikit-learn: 569 samples, 30 numeric features, 2 classes (`0 = malignant`, `1 = benign`), no missing values.

## ML pipeline

```
Load data -> Inspect -> Stratified train/test split
-> Preprocess (StandardScaler) -> Fit model (Logistic Regression)
-> Evaluate -> Save pipeline (joblib) -> Reload -> Predict
```

The scaler and the classifier live inside one scikit-learn `Pipeline`. The scaler is fitted on the training data only, which prevents data leakage, and the exact same fitted object is saved and reloaded for prediction.

## Model choice

Logistic Regression: simple, fast, and a strong baseline for this dataset. No hyperparameter tuning (the assignment does not require it).

## Evaluation results

Test set of 114 samples (`TEST_SIZE=0.2`, `RANDOM_STATE=42`):


| Metric    | Value  |
| --------- | ------ |
| Accuracy  | 0.9825 |
| Precision | 0.9861 |
| Recall    | 0.9861 |
| F1        | 0.9861 |

Confusion matrix (rows = true, columns = predicted): `[[41, 1], [1, 71]]`

## Folder structure

```
ml-production-project/
|-- notebooks/01_exploration.ipynb   # experiments and validation record
|-- production_app/
|   |-- config.py          # settings from environment variables
|   |-- logging_config.py  # logging set up once
|   |-- data.py            # load dataset, train/test split
|   |-- preprocessing.py   # preprocessing steps
|   |-- training.py        # build and fit the pipeline
|   |-- evaluation.py      # classification metrics
|   |-- model_service.py   # save/load with joblib, predict
|   |-- main.py            # orchestrates the workflow
|   |-- schemas.py         # Pydantic request/response models
|   `-- api.py             # FastAPI endpoints
|-- models/                # saved model artifact (recreated by training)
|-- run.py                 # command-line entry point
|-- .env.example
|-- .pre-commit-config.yaml
|-- pyproject.toml
`-- uv.lock
```

## Setup and installation

### Prerequisites

* Git
* [uv](https://docs.astral.sh/uv/) (it also installs the Python version declared in `.python-version`)
* VS Code (recommended)

### Steps

https://github.com/hager678/ml-production-project.gitgit clone <your-repository-url>
cd ml-production-project

# Create the virtual environment and install exact locked dependencies
uv sync

# Create your local settings file
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env

### Configuration

All settings are read through `production_app/config.py` from `.env`:


| Variable       | Meaning                         | Default                             |
| -------------- | ------------------------------- | ----------------------------------- |
| `ENVIRONMENT`  | Environment name                | `development`                       |
| `MODEL_PATH`   | Where the model is saved/loaded | `models/breast_cancer_model.joblib` |
| `LOG_LEVEL`    | Logging level                   | `INFO`                              |
| `TEST_SIZE`    | Fraction used for testing       | `0.2`                               |
| `RANDOM_STATE` | Random seed                     | `42`                                |

## Running

```bash
# 1. Train, evaluate and save the pipeline to models/
uv run python run.py train

# 2. Predict with the saved pipeline (no retraining)
uv run python run.py predict

# Or predict with your own 30 comma-separated feature values
uv run python run.py predict --values "17.99,10.38,122.8,1001,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,25.38,17.33,184.6,2019,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189"
```

If you run `predict` before `train`, the app logs a clear error asking you to train first.

## Code quality

```bash
uv run pre-commit install          # run hooks automatically on each commit
uv run pre-commit run --all-files  # run all hooks manually
```

Hooks: whitespace/EOF/YAML checks, Ruff (lint), Black (format).

## Notebook

`notebooks/01_exploration.ipynb` is the experimentation record. Open it in VS Code and select the `.venv` kernel (created by `uv sync`).

## Assignment 02: serving the model with FastAPI

Added on top of Assignment 01: `production_app/schemas.py`, `production_app/api.py` and the `fastapi` and `uvicorn` dependencies. The dataset, pipeline and saved artifact are unchanged.

```
HTTP/JSON request -> FastAPI endpoint -> Pydantic validation
-> saved scikit-learn pipeline -> JSON response
```

The model is loaded once at startup. No training happens inside a request.

### Start and stop

```bash
uv sync
uv run python run.py train     # creates the saved artifact if it is missing
uv run uvicorn production_app.api:app
```

Open http://127.0.0.1:8000/docs for Swagger UI. Press `Ctrl+C` to stop.

### GET /health

* `200`: `{"status": "healthy", "model_loaded": true}`
* `503`: `{"status": "unhealthy", "model_loaded": false}`

### POST /predict

The body is one JSON object with all 30 features, named exactly as in the dataset (with spaces). The base names are `radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave points`, `symmetry` and `fractal dimension`, each as `mean X`, `X error` and `worst X`.

Rules: all values are finite numbers (strings are rejected) and `>= 0`; mean and worst radius, perimeter and area are `> 0`; extra fields are rejected.

Example request:

```json
{
  "mean radius": 17.99,
  "mean texture": 10.38,
  "mean perimeter": 122.8,
  "mean area": 1001.0,
  "mean smoothness": 0.1184,
  "mean compactness": 0.2776,
  "mean concavity": 0.3001,
  "mean concave points": 0.1471,
  "mean symmetry": 0.2419,
  "mean fractal dimension": 0.07871,
  "radius error": 1.095,
  "texture error": 0.9053,
  "perimeter error": 8.589,
  "area error": 153.4,
  "smoothness error": 0.006399,
  "compactness error": 0.04904,
  "concavity error": 0.05373,
  "concave points error": 0.01587,
  "symmetry error": 0.03003,
  "fractal dimension error": 0.006193,
  "worst radius": 25.38,
  "worst texture": 17.33,
  "worst perimeter": 184.6,
  "worst area": 2019.0,
  "worst smoothness": 0.1622,
  "worst compactness": 0.6656,
  "worst concavity": 0.7119,
  "worst concave points": 0.2654,
  "worst symmetry": 0.4601,
  "worst fractal dimension": 0.1189
}
```

Response (`200`):

```json
{"predicted_class": 0, "class_label": "malignant"}
```


| Status | When                                                                   |
| ------ | ---------------------------------------------------------------------- |
| `422`  | Missing or extra field, wrong type, out-of-range value, malformed JSON |
| `503`  | The model could not be loaded                                          |
| `500`  | Unexpected prediction failure (details are only in the server log)     |

### Troubleshooting

* `503`: run `uv run python run.py train`, check `MODEL_PATH`, then restart the server.
* Port already in use: add `--port 8001` to the start command.
* Python 3.15 not found: update uv, then run `uv sync` again.

A breast cancer classifier built in two stages: first explored in a notebook, then refactored into a clean, reproducible Python application.

## Project goal

Practice production-style Python engineering: separation of responsibilities, configuration through environment variables, logging, exception handling, model serialization, and code-quality tooling. Model accuracy is not the focus.

## Dataset

[Breast Cancer Wisconsin (Diagnostic)](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html), bundled with scikit-learn: 569 samples, 30 numeric features, 2 classes (`0 = malignant`, `1 = benign`), no missing values.

## ML pipeline

```
Load data -> Inspect -> Stratified train/test split
-> Preprocess (StandardScaler) -> Fit model (Logistic Regression)
-> Evaluate -> Save pipeline (joblib) -> Reload -> Predict
```

The scaler and the classifier live inside one scikit-learn `Pipeline`. The scaler is fitted on the training data only, which prevents data leakage, and the exact same fitted object is saved and reloaded for prediction.

## Model choice

Logistic Regression: simple, fast, and a strong baseline for this dataset. No hyperparameter tuning (the assignment does not require it).

## Evaluation results

Test set of 114 samples (`TEST_SIZE=0.2`, `RANDOM_STATE=42`):


| Metric    | Value  |
| --------- | ------ |
| Accuracy  | 0.9825 |
| Precision | 0.9861 |
| Recall    | 0.9861 |
| F1        | 0.9861 |

Confusion matrix (rows = true, columns = predicted): `[[41, 1], [1, 71]]`

## Folder structure

```
ml-production-project/
|-- notebooks/01_exploration.ipynb   # experiments and validation record
|-- production_app/
|   |-- config.py          # settings from environment variables
|   |-- logging_config.py  # logging set up once
|   |-- data.py            # load dataset, train/test split
|   |-- preprocessing.py   # preprocessing steps
|   |-- training.py        # build and fit the pipeline
|   |-- evaluation.py      # classification metrics
|   |-- model_service.py   # save/load with joblib, predict
|   |-- main.py            # orchestrates the workflow
|   |-- schemas.py         # Pydantic request/response models
|   `-- api.py             # FastAPI endpoints
|-- models/                # saved model artifact (recreated by training)
|-- run.py                 # command-line entry point
|-- .env.example
|-- .pre-commit-config.yaml
|-- pyproject.toml
`-- uv.lock
```

## Setup and installation

### Prerequisites

* Git
* [uv](https://docs.astral.sh/uv/) (it also installs the Python version declared in `.python-version`)
* VS Code (recommended)

### Steps

```bash
git clone <your-repository-url>
cd ml-production-project

# Create the virtual environment and install exact locked dependencies
uv sync

# Create your local settings file
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env
```

### Configuration

All settings are read through `production_app/config.py` from `.env`:


| Variable       | Meaning                         | Default                             |
| -------------- | ------------------------------- | ----------------------------------- |
| `ENVIRONMENT`  | Environment name                | `development`                       |
| `MODEL_PATH`   | Where the model is saved/loaded | `models/breast_cancer_model.joblib` |
| `LOG_LEVEL`    | Logging level                   | `INFO`                              |
| `TEST_SIZE`    | Fraction used for testing       | `0.2`                               |
| `RANDOM_STATE` | Random seed                     | `42`                                |

## Running

```bash
# 1. Train, evaluate and save the pipeline to models/
uv run python run.py train

# 2. Predict with the saved pipeline (no retraining)
uv run python run.py predict

# Or predict with your own 30 comma-separated feature values
uv run python run.py predict --values "17.99,10.38,122.8,1001,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,25.38,17.33,184.6,2019,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189"
```

If you run `predict` before `train`, the app logs a clear error asking you to train first.

## Code quality

```bash
uv run pre-commit install          # run hooks automatically on each commit
uv run pre-commit run --all-files  # run all hooks manually
```

Hooks: whitespace/EOF/YAML checks, Ruff (lint), Black (format).

## Notebook

`notebooks/01_exploration.ipynb` is the experimentation record. Open it in VS Code and select the `.venv` kernel (created by `uv sync`).

## Assignment 02: serving the model with FastAPI

Added on top of Assignment 01: `production_app/schemas.py`, `production_app/api.py` and the `fastapi` and `uvicorn` dependencies. The dataset, pipeline and saved artifact are unchanged.

```
HTTP/JSON request -> FastAPI endpoint -> Pydantic validation
-> saved scikit-learn pipeline -> JSON response
```

The model is loaded once at startup. No training happens inside a request.

### Start and stop

```bash
uv sync
uv run python run.py train     # creates the saved artifact if it is missing
uv run uvicorn production_app.api:app
```

Open http://127.0.0.1:8000/docs for Swagger UI. Press `Ctrl+C` to stop.

### GET /health

* `200`: `{"status": "healthy", "model_loaded": true}`
* `503`: `{"status": "unhealthy", "model_loaded": false}`

### POST /predict

The body is one JSON object with all 30 features, named exactly as in the dataset (with spaces). The base names are `radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave points`, `symmetry` and `fractal dimension`, each as `mean X`, `X error` and `worst X`.

Rules: all values are finite numbers (strings are rejected) and `>= 0`; mean and worst radius, perimeter and area are `> 0`; extra fields are rejected.

Example request:

```json
{
  "mean radius": 17.99,
  "mean texture": 10.38,
  "mean perimeter": 122.8,
  "mean area": 1001.0,
  "mean smoothness": 0.1184,
  "mean compactness": 0.2776,
  "mean concavity": 0.3001,
  "mean concave points": 0.1471,
  "mean symmetry": 0.2419,
  "mean fractal dimension": 0.07871,
  "radius error": 1.095,
  "texture error": 0.9053,
  "perimeter error": 8.589,
  "area error": 153.4,
  "smoothness error": 0.006399,
  "compactness error": 0.04904,
  "concavity error": 0.05373,
  "concave points error": 0.01587,
  "symmetry error": 0.03003,
  "fractal dimension error": 0.006193,
  "worst radius": 25.38,
  "worst texture": 17.33,
  "worst perimeter": 184.6,
  "worst area": 2019.0,
  "worst smoothness": 0.1622,
  "worst compactness": 0.6656,
  "worst concavity": 0.7119,
  "worst concave points": 0.2654,
  "worst symmetry": 0.4601,
  "worst fractal dimension": 0.1189
}
```

Response (`200`):

```json
{"predicted_class": 0, "class_label": "malignant"}
```


| Status | When                                                                   |
| ------ | ---------------------------------------------------------------------- |
| `422`  | Missing or extra field, wrong type, out-of-range value, malformed JSON |
| `503`  | The model could not be loaded                                          |
| `500`  | Unexpected prediction failure (details are only in the server log)     |

### Troubleshooting

* `503`: run `uv run python run.py train`, check `MODEL_PATH`, then restart the server.
* Port already in use: add `--port 8001` to the start command.
* Python 3.15 not found: update uv, then run `uv sync` again.

# ML Production Project

A breast cancer classifier built in two stages: first explored in a notebook, then refactored into a clean, reproducible Python application.

## Project goal

Practice production-style Python engineering: separation of responsibilities, configuration through environment variables, logging, exception handling, model serialization, and code-quality tooling. Model accuracy is not the focus.

## Dataset

[Breast Cancer Wisconsin (Diagnostic)](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html), bundled with scikit-learn: 569 samples, 30 numeric features, 2 classes (`0 = malignant`, `1 = benign`), no missing values.

## ML pipeline

```
Load data -> Inspect -> Stratified train/test split
-> Preprocess (StandardScaler) -> Fit model (Logistic Regression)
-> Evaluate -> Save pipeline (joblib) -> Reload -> Predict
```

The scaler and the classifier live inside one scikit-learn `Pipeline`. The scaler is fitted on the training data only, which prevents data leakage, and the exact same fitted object is saved and reloaded for prediction.

## Model choice

Logistic Regression: simple, fast, and a strong baseline for this dataset. No hyperparameter tuning (the assignment does not require it).

## Evaluation results

Test set of 114 samples (`TEST_SIZE=0.2`, `RANDOM_STATE=42`):


| Metric    | Value  |
| --------- | ------ |
| Accuracy  | 0.9825 |
| Precision | 0.9861 |
| Recall    | 0.9861 |
| F1        | 0.9861 |

Confusion matrix (rows = true, columns = predicted): `[[41, 1], [1, 71]]`

## Folder structure

```
ml-production-project/
|-- notebooks/01_exploration.ipynb   # experiments and validation record
|-- production_app/
|   |-- config.py          # settings from environment variables
|   |-- logging_config.py  # logging set up once
|   |-- data.py            # load dataset, train/test split
|   |-- preprocessing.py   # preprocessing steps
|   |-- training.py        # build and fit the pipeline
|   |-- evaluation.py      # classification metrics
|   |-- model_service.py   # save/load with joblib, predict
|   |-- main.py            # orchestrates the workflow
|   |-- schemas.py         # Pydantic request/response models
|   `-- api.py             # FastAPI endpoints
|-- models/                # saved model artifact (recreated by training)
|-- run.py                 # command-line entry point
|-- .env.example
|-- .pre-commit-config.yaml
|-- pyproject.toml
`-- uv.lock
```

## Setup and installation

### Prerequisites

* Git
* [uv](https://docs.astral.sh/uv/) (it also installs the Python version declared in `.python-version`)
* VS Code (recommended)

### Steps

```bash
git clone <your-repository-url>
cd ml-production-project

# Create the virtual environment and install exact locked dependencies
uv sync

# Create your local settings file
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env
```

### Configuration

All settings are read through `production_app/config.py` from `.env`:


| Variable       | Meaning                         | Default                             |
| -------------- | ------------------------------- | ----------------------------------- |
| `ENVIRONMENT`  | Environment name                | `development`                       |
| `MODEL_PATH`   | Where the model is saved/loaded | `models/breast_cancer_model.joblib` |
| `LOG_LEVEL`    | Logging level                   | `INFO`                              |
| `TEST_SIZE`    | Fraction used for testing       | `0.2`                               |
| `RANDOM_STATE` | Random seed                     | `42`                                |

## Running

```bash
# 1. Train, evaluate and save the pipeline to models/
uv run python run.py train

# 2. Predict with the saved pipeline (no retraining)
uv run python run.py predict

# Or predict with your own 30 comma-separated feature values
uv run python run.py predict --values "17.99,10.38,122.8,1001,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,25.38,17.33,184.6,2019,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189"
```

If you run `predict` before `train`, the app logs a clear error asking you to train first.

## Code quality

```bash
uv run pre-commit install          # run hooks automatically on each commit
uv run pre-commit run --all-files  # run all hooks manually
```

Hooks: whitespace/EOF/YAML checks, Ruff (lint), Black (format).

## Notebook

`notebooks/01_exploration.ipynb` is the experimentation record. Open it in VS Code and select the `.venv` kernel (created by `uv sync`).

## Assignment 02: serving the model with FastAPI

Added on top of Assignment 01: `production_app/schemas.py`, `production_app/api.py` and the `fastapi` and `uvicorn` dependencies. The dataset, pipeline and saved artifact are unchanged.

```
HTTP/JSON request -> FastAPI endpoint -> Pydantic validation
-> saved scikit-learn pipeline -> JSON response
```

The model is loaded once at startup. No training happens inside a request.

### Start and stop

```bash
uv sync
uv run python run.py train     # creates the saved artifact if it is missing
uv run uvicorn production_app.api:app
```

Open http://127.0.0.1:8000/docs for Swagger UI. Press `Ctrl+C` to stop.

### GET /health

* `200`: `{"status": "healthy", "model_loaded": true}`
* `503`: `{"status": "unhealthy", "model_loaded": false}`

### POST /predict

The body is one JSON object with all 30 features, named exactly as in the dataset (with spaces). The base names are `radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave points`, `symmetry` and `fractal dimension`, each as `mean X`, `X error` and `worst X`.

Rules: all values are finite numbers (strings are rejected) and `>= 0`; mean and worst radius, perimeter and area are `> 0`; extra fields are rejected.

Example request:

```json
{
  "mean radius": 17.99,
  "mean texture": 10.38,
  "mean perimeter": 122.8,
  "mean area": 1001.0,
  "mean smoothness": 0.1184,
  "mean compactness": 0.2776,
  "mean concavity": 0.3001,
  "mean concave points": 0.1471,
  "mean symmetry": 0.2419,
  "mean fractal dimension": 0.07871,
  "radius error": 1.095,
  "texture error": 0.9053,
  "perimeter error": 8.589,
  "area error": 153.4,
  "smoothness error": 0.006399,
  "compactness error": 0.04904,
  "concavity error": 0.05373,
  "concave points error": 0.01587,
  "symmetry error": 0.03003,
  "fractal dimension error": 0.006193,
  "worst radius": 25.38,
  "worst texture": 17.33,
  "worst perimeter": 184.6,
  "worst area": 2019.0,
  "worst smoothness": 0.1622,
  "worst compactness": 0.6656,
  "worst concavity": 0.7119,
  "worst concave points": 0.2654,
  "worst symmetry": 0.4601,
  "worst fractal dimension": 0.1189
}
```

Response (`200`):

```json
{"predicted_class": 0, "class_label": "malignant"}
```


| Status | When                                                                   |
| ------ | ---------------------------------------------------------------------- |
| `422`  | Missing or extra field, wrong type, out-of-range value, malformed JSON |
| `503`  | The model could not be loaded                                          |
| `500`  | Unexpected prediction failure (details are only in the server log)     |

### Troubleshooting

* `503`: run `uv run python run.py train`, check `MODEL_PATH`, then restart the server.
* Port already in use: add `--port 8001` to the start command.
* Python 3.15 not found: update uv, then run `uv sync` again.

A breast cancer classifier built in two stages: first explored in a notebook, then refactored into a clean, reproducible Python application.

## Project goal

Practice production-style Python engineering: separation of responsibilities, configuration through environment variables, logging, exception handling, model serialization, and code-quality tooling. Model accuracy is not the focus.

## Dataset

[Breast Cancer Wisconsin (Diagnostic)](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html), bundled with scikit-learn: 569 samples, 30 numeric features, 2 classes (`0 = malignant`, `1 = benign`), no missing values.

## ML pipeline

```
Load data -> Inspect -> Stratified train/test split
-> Preprocess (StandardScaler) -> Fit model (Logistic Regression)
-> Evaluate -> Save pipeline (joblib) -> Reload -> Predict
```

The scaler and the classifier live inside one scikit-learn `Pipeline`. The scaler is fitted on the training data only, which prevents data leakage, and the exact same fitted object is saved and reloaded for prediction.

## Model choice

Logistic Regression: simple, fast, and a strong baseline for this dataset. No hyperparameter tuning (the assignment does not require it).

## Evaluation results

Test set of 114 samples (`TEST_SIZE=0.2`, `RANDOM_STATE=42`):


| Metric    | Value  |
| --------- | ------ |
| Accuracy  | 0.9825 |
| Precision | 0.9861 |
| Recall    | 0.9861 |
| F1        | 0.9861 |

Confusion matrix (rows = true, columns = predicted): `[[41, 1], [1, 71]]`

## Folder structure

```
ml-production-project/
|-- notebooks/01_exploration.ipynb   # experiments and validation record
|-- production_app/
|   |-- config.py          # settings from environment variables
|   |-- logging_config.py  # logging set up once
|   |-- data.py            # load dataset, train/test split
|   |-- preprocessing.py   # preprocessing steps
|   |-- training.py        # build and fit the pipeline
|   |-- evaluation.py      # classification metrics
|   |-- model_service.py   # save/load with joblib, predict
|   `-- main.py            # orchestrates the workflow
|-- models/                # saved model artifact (recreated by training)
|-- run.py                 # command-line entry point
|-- .env.example
|-- .pre-commit-config.yaml
|-- pyproject.toml
`-- uv.lock
```

## Setup and installation

### Prerequisites

* Git
* [uv](https://docs.astral.sh/uv/) (it also installs the Python version declared in `.python-version`)
* VS Code (recommended)

### Steps

```bash
git clone <your-repository-url>
cd ml-production-project

# Create the virtual environment and install exact locked dependencies
uv sync

# Create your local settings file
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env
```

### Configuration

All settings are read through `production_app/config.py` from `.env`:


| Variable       | Meaning                         | Default                             |
| -------------- | ------------------------------- | ----------------------------------- |
| `ENVIRONMENT`  | Environment name                | `development`                       |
| `MODEL_PATH`   | Where the model is saved/loaded | `models/breast_cancer_model.joblib` |
| `LOG_LEVEL`    | Logging level                   | `INFO`                              |
| `TEST_SIZE`    | Fraction used for testing       | `0.2`                               |
| `RANDOM_STATE` | Random seed                     | `42`                                |

## Running

```bash
# 1. Train, evaluate and save the pipeline to models/
uv run python run.py train

# 2. Predict with the saved pipeline (no retraining)
uv run python run.py predict

# Or predict with your own 30 comma-separated feature values
uv run python run.py predict --values "17.99,10.38,122.8,1001,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,25.38,17.33,184.6,2019,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189"
```

If you run `predict` before `train`, the app logs a clear error asking you to train first.

## Code quality

```bash
uv run pre-commit install          # run hooks automatically on each commit
uv run pre-commit run --all-files  # run all hooks manually
```

Hooks: whitespace/EOF/YAML checks, Ruff (lint), Black (format).

## Notebook

`notebooks/01_exploration.ipynb` is the experimentation record. Open it in VS Code and select the `.venv` kernel (created by `uv sync`).
