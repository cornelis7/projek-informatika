"""
model_xgboost.py
================
Model 2: XGBoost (gradient boosting dari banyak pohon keputusan kecil).

Tiap pohon baru memperbaiki kesalahan pohon-pohon sebelumnya. Mampu menangkap
hubungan non-linear. XGBoost menghasilkan 1 nilai per model, jadi kita latih
satu model untuk tiap target (4 model kecil).

early_stopping: pelatihan berhenti sendiri kalau error di data validasi tidak
membaik selama 30 pohon, supaya tidak overfitting.
"""

import numpy as np
from xgboost import XGBRegressor


def latih_dan_prediksi(d, seed=42):
    daftar_model, prediksi = [], []
    for i, nama in enumerate(d["target"]):
        model = XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            early_stopping_rounds=30,
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(
            d["X_tab_latih"], d["y_latih"][:, i],
            eval_set=[(d["X_tab_val"], d["y_val"][:, i])],
            verbose=False,
        )
        
        daftar_model.append(model)
        prediksi.append(model.predict(d["X_tab_uji"]))
    return daftar_model, np.column_stack(prediksi)
