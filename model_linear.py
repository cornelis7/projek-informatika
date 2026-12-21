"""
model_linear.py
===============
Model 1: Linear Regression.

Menebak tiap target sebagai jumlah berbobot dari semua fitur (garis lurus
di ruang banyak dimensi). Sederhana, cepat, dan jadi pembanding dasar:
kalau model rumit tidak bisa mengalahkan ini, kerumitannya tidak sepadan.
"""

from sklearn.linear_model import LinearRegression


def latih_dan_prediksi(d, seed=42):
    model = LinearRegression()
    model.fit(d["X_tab_latih"], d["y_latih"])      # satu model untuk 4 target sekaligus
    return model, model.predict(d["X_tab_uji"])
