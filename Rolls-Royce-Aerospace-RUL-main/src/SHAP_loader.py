import sys
import os
import torch

sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from data_loader import load_dataset
from preprocessing import preprocess_data
from sequence_generator import create_sequences
from explainability import compute_shap
from model import BiGRU

# load dataset to get features and X_test
train_df, test_df = load_dataset("FD004")
train_df, test_df, features = preprocess_data(train_df, test_df)
X_test, y_test = create_sequences(test_df, features)

best_model = BiGRU(input_dim=len(features))

best_model.load_state_dict(

    torch.load(

        "models/bigru.pt"
    )
)

compute_shap(
    best_model,
    X_test
)