import torch
import shap
import numpy as np
from src.explainability import compute_shap
from src.model import BiGRU
from src.data_loader import load_dataset
from src.preprocessing import preprocess_data
from src.sequence_generator import create_sequences

train_df, test_df = load_dataset('FD004')
train_df, test_df, features = preprocess_data(train_df, test_df)
X_test, y_test = create_sequences(test_df, features)

model = BiGRU(input_dim=len(features))
model.load_state_dict(torch.load('models/bigru.pt'))
model.eval()

background = torch.tensor(X_test[:100]).float()
explainer = shap.GradientExplainer(model, background)

sv = explainer.shap_values(torch.tensor(X_test[:10]).float())
print("is list:", isinstance(sv, list))
if isinstance(sv, list):
    print("len:", len(sv))
    print("type of first:", type(sv[0]))
    print("shape of first:", sv[0].shape)
else:
    print("type:", type(sv))
    print("shape:", sv.shape)
