# ~/projects/protlig/nb/testings/xgb_probe.py
import os
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
print("step 1: importing xgboost", flush=True)
import xgboost
print("step 2: xgboost", xgboost.__version__, flush=True)

from xgboost import XGBClassifier
rng = np.random.default_rng(0)
Xs = rng.integers(0, 2, size=(2000, 2048)).astype(np.float32)
ys = rng.integers(0, 2, size=2000)

print("step 3: fitting on synthetic data", flush=True)
m = XGBClassifier(n_estimators=10, max_depth=4, tree_method="hist", n_jobs=1)
m.fit(Xs, ys)
print("step 4: fit completed", flush=True)