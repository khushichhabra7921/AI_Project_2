import sys
import os

sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

import torch
import json
import os

from data_loader import load_dataset
from preprocessing import preprocess_data
from sequence_generator import create_sequences
from evaluate import evaluate_model
from model import (
    LSTM,
    GRU,
    BiGRU,
    BiLSTM,
    CNN_BiLSTM,
)

from model_attention import BiLSTM_Attention


from model_tcn import TCN


# -------------------
# load dataset FD004
# -------------------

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


from torch.utils.data import TensorDataset, DataLoader

test_dataset = TensorDataset(
    torch.tensor(X_test).float(),
    torch.tensor(y_test).float()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False
)


# -------------------
# model dictionary
# -------------------

models = {

    "lstm_baseline":
        LSTM(input_dim=len(features)),

    "gru":
        GRU(input_dim=len(features)),

    "bigru":
        BiGRU(input_dim=len(features)),

    "bilstm":
        BiLSTM(input_dim=len(features)),

    "cnn_bilstm":
        CNN_BiLSTM(input_dim=len(features)),

    "bilstm_attention":
        BiLSTM_Attention(input_dim=len(features)),

    "tcn":
        TCN(input_dim=len(features))
}


# -------------------
# evaluate each model
# -------------------

all_metrics = {}

for name, model in models.items():

    print("\nLoading", name)

    model.load_state_dict(
        torch.load(
            f"models/{name}.pt"
        )
    )

    metrics, preds, y_true = evaluate_model(
        model,
        test_loader
    )

    all_metrics[name] = {

        k: float(v)

        for k,v in metrics.items()
    }

    print(metrics)


# -------------------
# save combined results
# -------------------

os.makedirs("results", exist_ok=True)

with open(

    "results/final_metrics_FD004.json",

    "w"

) as f:

    json.dump(

        all_metrics,

        f,

        indent=4
    )


print("\nAll metrics saved!")