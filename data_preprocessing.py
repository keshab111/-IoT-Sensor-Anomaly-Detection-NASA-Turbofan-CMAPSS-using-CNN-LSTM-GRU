# iot-anomaly-detection — GitHub-ready project files

This document contains all files you asked for. Copy each file into your repository with the exact filename shown.

---

## `requirements.txt`

```
numpy
pandas
scikit-learn
tensorflow>=2.9
matplotlib
tqdm
joblib
seaborn
jupyter
```

---

## `src/data_preprocessing.py`

```python
"""data_preprocessing.py
Helpers to load CMAPSS (NASA Turbofan) data, compute RUL and basic cleaning.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

COLS = ["engine_id","cycle"] + [f"op_setting_{i+1}" for i in range(3)] + [f"s{i+1}" for i in range(21)]


def load_cmapss(path: str) -> pd.DataFrame:
    """Load a CMAPSS-style text file into a DataFrame."""
    df = pd.read_csv(path, sep='\s+', header=None, names=COLS)
    return df


def add_rul_and_label(df: pd.DataFrame, horizon: int = 30) -> pd.DataFrame:
    """Add Remaining Useful Life (RUL) and binary label (failure within horizon)."""
    df = df.copy()
    max_cycle = df.groupby('engine_id')['cycle'].transform('max')
    df['RUL'] = max_cycle - df['cycle']
    df['label'] = (df['RUL'] <= horizon).astype(int)
    return df


class FeatureScaler:
    """Wrapper around StandardScaler for sensor + op settings."""
    def __init__(self):
        self.scaler = StandardScaler()
        self.features = [f"op_setting_{i+1}" for i in range(3)] + [f"s{i+1}" for i in range(21)]

    def fit(self, df: pd.DataFrame):
        self.scaler.fit(df[self.features].values)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df_ = df.copy()
        df_[self.features] = self.scaler.transform(df_[self.features].values)
        return df_

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.fit(df)
        return self.transform(df)

    def save(self, path: str):
        joblib.dump({'scaler': self.scaler, 'features': self.features}, path)

    def load(self, path: str):
        obj = joblib.load(path)
        self.scaler = obj['scaler']
        self.features = obj['features']


if __name__ == '__main__':
    print("This module provides utilities for preprocessing. Run train.py to execute pipeline.")
```

---

## `src/build_sequences.py`

```python
"""build_sequences.py
Create sliding windows (sequences) from the preprocessed CMAPSS dataframe.
"""
import numpy as np
import pandas as pd


def create_sequences(df: pd.DataFrame, seq_len: int = 50, features=None):
    """Create sequences (sliding windows) per engine.

    Returns:
        X: np.ndarray (N, seq_len, n_features)
        y: np.ndarray (N,)
        engine_ids: np.ndarray (N,)
    """
    if features is None:
        features = [f"op_setting_{i+1}" for i in range(3)] + [f"s{i+1}" for i in range(21)]

    sequences = []
    labels = []
    engines = []

    df_sorted = df.sort_values(['engine_id', 'cycle'])

    for eng_id, group in df_sorted.groupby('engine_id'):
        data = group[features].values
        labs = group['label'].values
        n = len(data)
        if n < seq_len:
            # skip short engines; alternatively pad if you want
            continue
        for end in range(seq_len, n+1):
            start = end - seq_len
            seq = data[start:end]
            label = labs[end-1]  # label at last timestep
            sequences.append(seq)
            labels.append(label)
            engines.append(eng_id)

    X = np.asarray(sequences, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)
    engine_ids = np.asarray(engines, dtype=np.int32)
    return X, y, engine_ids


if __name__ == '__main__':
    print("Utility to create sequences from CMAPSS dataframe.")
```

---

## `src/models.py`

```python
"""models.py
Keras model definitions: CNN-LSTM and GRU classifiers.
"""
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers


def build_cnn_lstm(input_shape, lr=1e-3):
    """CNN-LSTM classifier. input_shape = (seq_len, n_features)"""
    inp = layers.Input(shape=input_shape)
    # Conv over time dimension
    x = layers.Conv1D(64, kernel_size=3, padding='same', activation='relu')(inp)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(128, kernel_size=3, padding='same', activation='relu')(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=False))(x)
    x = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(1, activation='sigmoid')(x)

    model = models.Model(inputs=inp, outputs=out)
    model.compile(optimizer=optimizers.Adam(lr), loss='binary_crossentropy', metrics=[tf.keras.metrics.AUC(name='auc')])
    return model


def build_gru(input_shape, lr=1e-3):
    inp = layers.Input(shape=input_shape)
    x = layers.GRU(128, return_sequences=True)(inp)
    x = layers.GRU(64, return_sequences=False)(x)
    x = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(1, activation='sigmoid')(x)
    model = models.Model(inputs=inp, outputs=out)
    model.compile(optimizer=optimizers.Adam(lr), loss='binary_crossentropy', metrics=[tf.keras.metrics.AUC(name='auc')])
    return model


if __name__ == '__main__':
    print("Model definitions for CNN-LSTM and GRU")
```

---

## `src/train.py`

```python
"""train.py
Train pipeline: load data, preprocess, build sequences, train models, save artifacts.
Usage:
    python src/train.py --train_path data/train_FD001.txt
"""
import argparse
import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import tensorflow as tf

from data_preprocessing import load_cmapss, add_rul_and_label, FeatureScaler
from build_sequences import create_sequences
from models import build_cnn_lstm, build_gru


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--train_path', type=str, required=True)
    p.add_argument('--seq_len', type=int, default=50)
    p.add_argument('--horizon', type=int, default=30)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--model_dir', type=str, default='saved_models')
    return p.parse_args()


def train_pipeline(args):
    os.makedirs(args.model_dir, exist_ok=True)
    print('Loading data...')
    df = load_cmapss(args.train_path)
    df = add_rul_and_label(df, horizon=args.horizon)

    scaler = FeatureScaler()
    df = scaler.fit_transform(df)
    scaler.save(os.path.join(args.model_dir, 'scaler.joblib'))

    features = scaler.features
    X, y, engines = create_sequences(df, seq_len=args.seq_len, features=features)
    print('Sequence shape:', X.shape, 'Labels distribution:', np.bincount(y))

    # split by engine id to avoid leakage
    eng_ids = np.unique(engines)
    train_eng, val_eng = train_test_split(eng_ids, test_size=0.2, random_state=42)
    train_idx = np.isin(engines, train_eng)
    val_idx = np.isin(engines, val_eng)

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    print('Train/Val shapes:', X_train.shape, X_val.shape)

    # class weights
    pos = y_train.sum()
    neg = len(y_train) - pos
    class_weight = {0: 1.0, 1: (neg/pos) if pos > 0 else 1.0}
    print('Class weights:', class_weight)

    # CNN-LSTM
    cnn_model = build_cnn_lstm(X_train.shape[1:])
    cnn_ckpt = ModelCheckpoint(os.path.join(args.model_dir, 'cnn_lstm.h5'), monitor='val_auc', mode='max', save_best_only=True)
    early = EarlyStopping(monitor='val_auc', mode='max', patience=8, restore_best_weights=True)
    cnn_model.fit(X_train, y_train, validation_data=(X_val, y_val), batch_size=args.batch_size, epochs=args.epochs,
                  class_weight=class_weight, callbacks=[cnn_ckpt, early], verbose=2)

    # GRU
    gru_model = build_gru(X_train.shape[1:])
    gru_ckpt = ModelCheckpoint(os.path.join(args.model_dir, 'gru.h5'), monitor='val_auc', mode='max', save_best_only=True)
    early2 = EarlyStopping(monitor='val_auc', mode='max', patience=8, restore_best_weights=True)
    gru_model.fit(X_train, y_train, validation_data=(X_val, y_val), batch_size=args.batch_size, epochs=args.epochs,
                  class_weight=class_weight, callbacks=[gru_ckpt, early2], verbose=2)

    print('Training finished. Models saved to', args.model_dir)


if __name__ == '__main__':
    args = parse_args()
    train_pipeline(args)
```

---

## `src/evaluate.py`

```python
"""evaluate.py
Evaluate saved models on validation/test sequences and print metrics.
Usage:
    python src/evaluate.py --model_path saved_models/cnn_lstm.h5 --test_path data/test_FD001.txt --scaler saved_models/scaler.joblib
"""
import argparse
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, confusion_matrix
import joblib

import tensorflow as tf
from data_preprocessing import load_cmapss, add_rul_and_label, FeatureScaler
from build_sequences import create_sequences


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path', type=str, required=True)
    p.add_argument('--test_path', type=str, required=True)
    p.add_argument('--scaler', type=str, required=True)
    p.add_argument('--seq_len', type=int, default=50)
    p.add_argument('--horizon', type=int, default=30)
    return p.parse_args()


def evaluate(model_path, test_path, scaler_path, seq_len=50, horizon=30):
    print('Loading model...', model_path)
    model = tf.keras.models.load_model(model_path)

    print('Loading test data...')
    df = load_cmapss(test_path)
    df = add_rul_and_label(df, horizon=horizon)

    scaler = FeatureScaler()
    scaler.load(scaler_path)
    df = scaler.transform(df)

    X, y, engines = create_sequences(df, seq_len=seq_len, features=scaler.features)
    print('Test sequences:', X.shape)

    preds = model.predict(X).ravel()
    auc = roc_auc_score(y, preds) if len(np.unique(y)) > 1 else float('nan')
    preds_bin = (preds >= 0.5).astype(int)
    f1 = f1_score(y, preds_bin, zero_division=0)
    prec = precision_score(y, preds_bin, zero_division=0)
    rec = recall_score(y, preds_bin, zero_division=0)
    cm = confusion_matrix(y, preds_bin)

    print(f"AUC: {auc:.4f}")
    print(f"F1: {f1:.4f} Precision: {prec:.4f} Recall: {rec:.4f}")
    print('Confusion matrix:')
    print(cm)


if __name__ == '__main__':
    args = parse_args()
    evaluate(args.model_path, args.test_path, args.scaler, seq_len=args.seq_len, horizon=args.horizon)
```

---

## `notebooks/EDA_CMAPPSS.ipynb`

*The notebook is optional. Create one in your repo with exploratory data analysis: sensor distributions, RUL histograms, correlation heatmap, and example sequences.*

---

## `README.md`

(Already created in the canvas README block earlier — copy it to repo root.)

---

### Usage notes

* Put CMAPSS `train_FD001.txt` and `test_FD001.txt` in the `data/` folder before running.
* Run training example:

```
python src/train.py --train_path data/train_FD001.txt --seq_len 50 --horizon 30
```

* Evaluate a saved model:

```
python src/evaluate.py --model_path saved_models/cnn_lstm.h5 --test_path data/test_FD001.txt --scaler saved_models/scaler.joblib
```

---

If you want, I can now:

* generate the notebook `.ipynb` file contents,
* produce a `Dockerfile` + `requirements.txt` tuned for deployment,
* or convert the project into a single downloadable ZIP.

Tell me which next step you want.
