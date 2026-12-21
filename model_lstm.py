"""
model_lstm.py
=============
Model 3: LSTM (Long Short-Term Memory), jaringan saraf untuk data berurutan.

Berbeda dari dua model lain, LSTM membaca 24 jam riwayat SECARA BERURUTAN
(jam ke-1, ke-2, ... ke-24) dan menyimpan "ingatan" di antara langkah.
Arsitektur sama dengan LSTM v1/v2 sebelumnya: LSTM 64 -> LSTM 32 -> Dense.
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from tensorflow import keras
from tensorflow.keras import layers


def bangun_model(n_langkah, n_fitur, n_target):
    model = keras.Sequential([
        layers.Input(shape=(n_langkah, n_fitur)),
        layers.LSTM(64, return_sequences=True),   # keluarkan hasil di tiap jam, untuk lapisan berikutnya
        layers.LSTM(32),                          # ringkas seluruh urutan jadi 32 angka
        layers.Dense(32, activation="relu"),
        layers.Dense(n_target),                   # 4 keluaran: suhu, kelembapan, hujan, angin
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
    return model


def latih_dan_prediksi(d, seed=42):
    keras.utils.set_random_seed(seed)             # hasil bisa diulang (per seed)
    X = d["X_lstm_latih"]
    model = bangun_model(X.shape[1], X.shape[2], d["y_latih"].shape[1])

    berhenti_dini = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )
    riwayat = model.fit(
        X, d["y_latih"],
        validation_data=(d["X_lstm_val"], d["y_val"]),
        epochs=40, batch_size=256,
        callbacks=[berhenti_dini],
        verbose=0,
    )
    print(f"[LSTM] seed {seed}: berhenti di epoch {len(riwayat.history['loss'])}, "
          f"val_loss terbaik {min(riwayat.history['val_loss']):.4f}")
    return model, model.predict(d["X_lstm_uji"], verbose=0)
