from src.data_loader import load_FD001
from src.preprocessing import preprocess_data
from src.sequence_generator import create_sequences
from src.model import LSTM, BiLSTM, CNN_BiLSTM, GRU, BiGRU
from src.train import train_model
from src.evaluate import evaluate_model
from src.model_attention import BiLSTM_Attention
from src.model_tcn import TCN
from src.explainability import compute_shap

import torch
import numpy as np
import json
import os

from torch.utils.data import TensorDataset, DataLoader

# ------------------------------
# Load + preprocess data
# ------------------------------

train_df, test_df = load_FD001()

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

test_dataset = TensorDataset(
    torch.tensor(X_test).float(),
    torch.tensor(y_test).float()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)

# ------------------------------
# experiment saving function
# ------------------------------

def save_experiment(
    model,
    preds,
    metrics,
    name
):

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    torch.save(
        model.state_dict(),
        f"models/{name}.pt"
    )

    np.save(
        f"results/{name}_predictions.npy",
        preds
    )

    with open(
        f"results/{name}_metrics.json",
        "w"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=4
        )

    print(f"{name} saved!")

# ------------------------------
# models to train
# ------------------------------

models = {

    # "lstm_baseline":

    #     LSTM(
    #         input_dim=len(features)
    #     ),

    "bilstm":

        BiLSTM(
            input_dim=len(features)
        ),

    "cnn_bilstm":

        CNN_BiLSTM(
            input_dim=len(features)
        ),

    "bilstm_attention":

        BiLSTM_Attention(
            input_dim=len(features)
        ),

    "gru":

        GRU(
            input_dim=len(features)
        ),

    "bigru":

        BiGRU(
            input_dim=len(features)
        ),

    "tcn":

        TCN(
            input_dim=len(features)
        )
}

# ------------------------------
# training loop
# ------------------------------

for name, model in models.items():

    print("\n========================")
    print(f"Training {name}")
    print("========================")

    model = train_model(
        model,
        X_train,
        y_train,
        epochs=30
    )

    metrics, preds, y_true = evaluate_model(
        model,
        test_loader
    )

    print("RMSE:", metrics["rmse"])

    metrics = {

        "model": name,

        "RMSE": float(metrics["rmse"]),

        "MAE": float(metrics["mae"]),

        "R2": float(metrics["r2"]),

        "Accuracy": float(metrics["accuracy"]),

        "window": 30,

        "features": len(features),

        "epochs": 30
    }

    save_experiment(
        model,
        preds,
        metrics,
        name
    )

print("\nAll models trained successfully")

print("\nRunning SHAP explainability...")

shap_values = compute_shap(
    model,
    X_test
)