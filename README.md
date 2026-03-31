## Energy Theft Detection from Power Grid (Django + ML)

This project implements an **energy theft detection system** using **Django** for the web interface and **hybrid machine learning (CNN + classical models)** for prediction.

### 1. Project structure

- **Django project**: `energy_theft`
- **Apps**:
  - `monitoring`: UI, dashboards, user and consumption views
  - `ml_core`: ML pipeline (preprocessing, training, prediction services)
- **Dataset**:
  - Expected at  
    `C:\Users\maton\OneDrive\Desktop\pandas\data_sets\data set.csv`  
    You can change this in `energy_theft/settings.py` (`DATASET_PATH`).

### 2. Virtual environment & dependencies

From the project root (`BIT 314 PROJECT`):

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 3. Assumed dataset format

The training pipeline assumes a **tabular CSV** with one row per customer (or per time-window) including:

- `customer_id` – identifier of the user
- Feature columns (example – adjust to your actual dataset):
  - `avg_daily_kwh`
  - `max_daily_kwh`
  - `min_daily_kwh`
  - `std_daily_kwh`
  - `weekend_avg_kwh`
  - `night_avg_kwh`
  - `day_avg_kwh`
- `is_theft` – target label (0 = normal, 1 = theft)

You can **change feature names and target name** in:

- `ml_core/training.py` → `FEATURE_COLUMNS` and `TARGET_COLUMN`.

### 4. ML pipeline overview

Implemented in `ml_core/training.py` and exposed via the management command `train_models`:

- **Preprocessing**
  - Handles **missing values** (imputation)
  - **Scales numeric features**
  - **Encodes categorical features** where present
  - Splits the dataset into **train / validation / test** subsets
- **Hybrid models**
  - **1D CNN** (TensorFlow / Keras) treating the feature vector as a time-like sequence
  - **RandomForestClassifier**
  - **KNeighborsClassifier**
  - A **hybrid ensemble** that combines CNN + Random Forest + KNN by averaging their predicted probabilities
- **Comparison with existing techniques**
  - Baseline models (e.g. Logistic Regression) are trained and evaluated
  - Metrics (accuracy, precision, recall, F1, ROC-AUC) for **each model and the hybrid** are saved to `ml_models/metrics.json`

### 5. Train models & compare performance

After activating the virtualenv and installing dependencies:

```bash
python manage.py migrate
python manage.py train_models
```

This will:

- Load the CSV from `DATASET_PATH`
- Run preprocessing & splits
- Train:
  - CNN with simple hyperparameter tuning
  - Random Forest with hyperparameter tuning
  - KNN with hyperparameter tuning
  - Baseline Logistic Regression
- Evaluate and compare all models
- Save:
  - Preprocessing pipeline and individual models into `ml_models/`
  - Comparison metrics report to `ml_models/metrics.json`

### 6. Running the web system

After training is complete (so models exist on disk):

```bash
python manage.py runserver
```

Main features:

- **Dashboard** (`/`) – modern, card-based UI summarizing:
  - Total consumption
  - Number of users flagged for theft
  - A line chart of consumption over time (Chart.js)
- **Per-user view** – check consumption history and theft predictions per customer
- **Prediction form** – enter feature values for a user; the system:
  - Runs the **hybrid model** (CNN + other algorithms)
  - Shows **probability of theft** and decision
  - Logs the prediction to the database for visualization

### 7. Key files to review

- `energy_theft/settings.py`
  - `INSTALLED_APPS` for `monitoring`, `ml_core`, `rest_framework`
  - `DATASET_PATH` and `MODEL_DIR`
- `ml_core/training.py`
  - Full preprocessing and training pipeline
- `ml_core/management/commands/train_models.py`
  - CLI entry point for training
- `ml_core/service.py`
  - Lazy loading and inference using the hybrid model
- `monitoring/models.py`
  - `Customer` and `ConsumptionRecord`
- `monitoring/views.py`, `monitoring/urls.py`, templates under `templates/monitoring/`
  - Dashboards, graphs, and prediction form

### 8. Customizing to your dataset

- If your dataset has **different column names**, edit:
  - `FEATURE_COLUMNS` and `TARGET_COLUMN` in `ml_core/training.py`
- If your path to the CSV is different, update:
  - `DATASET_PATH` in `energy_theft/settings.py`

After changes, re-run:

```bash
python manage.py train_models
```

to retrain and regenerate the metrics.

"# agritec-system-for-controlling-soil-moisture" 
"# agritec-system-for-controlling-soil-moisture" 
"# Agritech-system-for-controlling-soil-moisture" 
"# Energy-theft-detection-in-power-grid-using-anomaly-detection-algorithm" 
