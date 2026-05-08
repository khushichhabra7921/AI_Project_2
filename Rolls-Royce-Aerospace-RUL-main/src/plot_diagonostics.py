import numpy as np
import matplotlib.pyplot as plt
import torch
import os

from sklearn.metrics import confusion_matrix
import seaborn as sns

from model import BiGRU
from data_loader import load_dataset
from preprocessing import preprocess_data
from sequence_generator import create_sequences


# -------------------------
# load dataset FD004
# -------------------------

train_df, test_df = load_dataset("FD004")

train_df, test_df, features = preprocess_data(
    train_df,
    test_df
)

X_train, y_train = create_sequences(
    train_df,
    features
)

X_test, y_test = create_sequences(
    test_df,
    features
)


# -------------------------
# load best model
# -------------------------

model = BiGRU(
    input_dim=len(features)
)

model.load_state_dict(
    torch.load("models/bigru.pt")
)

model.eval()


# -------------------------
# predictions
# -------------------------

with torch.no_grad():

    preds = model(

        torch.tensor(X_test).float()

    ).squeeze().numpy()


threshold = 30


y_true_class = (

    y_test <= threshold

).astype(int)


y_pred_class = (

    preds <= threshold

).astype(int)


os.makedirs("results/plots", exist_ok=True)


# =========================
# 1️⃣ Confusion Matrix
# =========================

cm = confusion_matrix(

    y_true_class,

    y_pred_class

)


plt.figure()

sns.heatmap(

    cm,

    annot=True,

    fmt="d"

)

plt.title("Failure Prediction Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.savefig(

    "results/plots/confusion_matrix_bigru.png"

)

plt.close()

print("Confusion matrix saved")


# =========================
# 2️⃣ Prediction vs Actual curve
# =========================

plt.figure()

plt.plot(

    y_test[:300],

    label="Actual RUL"

)

plt.plot(

    preds[:300],

    label="Predicted RUL"

)

plt.legend()

plt.title("Prediction vs Actual RUL")

plt.xlabel("Sample")

plt.ylabel("RUL")

plt.savefig(

    "results/plots/pred_vs_actual_curve.png"

)

plt.close()

print("Prediction curve saved")


# =========================
# 3️⃣ Scatter correlation plot
# =========================

plt.figure()

plt.scatter(

    y_test,

    preds,

    alpha=0.5

)

plt.xlabel("Actual RUL")

plt.ylabel("Predicted RUL")

plt.title("Prediction Correlation")

plt.savefig(

    "results/plots/pred_vs_actual_scatter.png"

)

plt.close()

print("Scatter plot saved")