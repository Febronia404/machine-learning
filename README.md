# 🛡️ Network Attack Detection — CIC-IDS2017

Binary classification of network traffic: is this connection **normal** or an **attack**?

Machine Learning course project. Three models are trained and compared
(Logistic Regression, Decision Tree, Random Forest), and the best one is used
inside a Streamlit demo app.

## Project structure

```
network-attack-detection/
├── data/                              # put the CIC-IDS2017 CSV files here
│   └── README.md
├── .streamlit/
│   └── config.toml                    # dark theme for the app
├── network_attack_detection.ipynb     # cleaning, EDA, training, evaluation
├── app.py                             # Streamlit demo
├── requirements.txt
├── .gitignore
└── README.md
```

After you run the notebook, these files appear in the folder:

```
model.pkl          # the trained model (used by app.py)
features.pkl       # the feature columns, in the right order
model_info.json    # the scores, shown in the app sidebar
```

## Dataset

CIC-IDS2017, from the Canadian Institute for Cybersecurity (UNB):
https://www.unb.ca/cic/datasets/ids-2017.html

Download the `MachineLearningCSV` version and put the 8 CSV files in the `data/` folder.
See `data/README.md`.

## Setup

```bash
pip install -r requirements.txt
```

On Windows, if `pip` or `streamlit` is not recognised in the terminal, use:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Run the notebook

1. Open this folder in VS Code
2. Install the **Python** and **Jupyter** extensions
3. Open `network_attack_detection.ipynb`
4. Click **Select Kernel** (top right) and choose your Python environment
5. Run all cells from top to bottom

The last cells create `model.pkl`, `features.pkl` and `model_info.json`.

## Run the demo app

Run this from the project folder, after the notebook:

```bash
streamlit run app.py
```

The app opens in the browser at `http://localhost:8501`. Upload a CSV with network flows,
or click **Run a demo sample** to use 300 rows from one of the files in `data/`.

## How the model is used

- The notebook cleans the data, drops the identifier columns (`Flow ID`, `Source IP`,
  `Destination IP`, `Timestamp`) and the label, and keeps the numeric features.
- The saved pipeline already contains the scaling step, so the app only has to:
  strip the spaces from the column names, keep the same feature columns in the same order,
  and drop rows with missing or infinite values.
- `0` = normal traffic, `1` = attack.

## Notes

- The full dataset has about 2.8 million rows. The notebook keeps a random sample
  of each CSV file (`SAMPLE_PER_FILE`) so it runs on a normal laptop; set it to `None`
  to use everything.
- `data/*.csv` and `model.pkl` are in `.gitignore` because they are too large for GitHub.
  Anyone who clones the repo runs the notebook once to rebuild the model.
