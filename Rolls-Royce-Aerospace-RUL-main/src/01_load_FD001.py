import os
import pandas as pd
import numpy as np

# -----------------------------------------------------------------------------
# 1. Load the dataset
# -----------------------------------------------------------------------------
print("Loading dataset...")
cols = ['engine_id','cycle','setting1','setting2','setting3']
for i in range(1,22):
    cols.append(f'sensor{i}')

script_dir = os.path.dirname(os.path.abspath(__file__))

train_df = pd.read_csv(
    os.path.join(script_dir, "../Dataset/train_FD004.txt"),
    sep=r"\s+",
    header=None,
    names=cols
)

test_df = pd.read_csv(
    os.path.join(script_dir, "../Dataset/test_FD004.txt"),
    sep=r"\s+",
    header=None,
    names=cols
)

truth_df = pd.read_csv(
    os.path.join(script_dir, "../Dataset/RUL_FD004.txt"),
    sep=r"\s+",
    header=None,
    names=["RUL"]
)

max_cycle_train = train_df.groupby("engine_id")["cycle"].max()
train_df["RUL"] = train_df["engine_id"].map(max_cycle_train) - train_df["cycle"]

max_cycle_test = test_df.groupby("engine_id")["cycle"].max()
truth_df["engine_id"] = truth_df.index + 1
truth_map = truth_df.set_index("engine_id")["RUL"]
test_df["RUL"] = test_df["engine_id"].map(max_cycle_test) - test_df["cycle"] + test_df["engine_id"].map(truth_map)

print("Dataset loaded successfully!")
print("\n" + "="*60)

print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)

print(train_df.head())

drop_cols = [
    "sensor1",
    "sensor5",
    "sensor6",
    "sensor10",
    "sensor16",
    "sensor18",
    "sensor19"
]

train_df = train_df.drop(columns=drop_cols)
test_df = test_df.drop(columns=drop_cols)

features = train_df.columns.drop(
    ["engine_id","cycle","RUL"]
)

print(len(features))

print(features)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

train_df[features] = scaler.fit_transform(train_df[features])

test_df[features] = scaler.transform(test_df[features])

print(train_df.head())

train_df["RUL"] = train_df["RUL"].clip(upper=125)
test_df["RUL"] = test_df["RUL"].clip(upper=125)

print(train_df.head())  

import numpy as np

def create_sequences(df, window=30):

    X=[]
    y=[]

    for engine in df.engine_id.unique():

        data = df[df.engine_id==engine]

        for i in range(len(data)-window):

            X.append(
                data.iloc[i:i+window][features].values
            )

            y.append(
                data.iloc[i+window]["RUL"]
            )

    return np.array(X), np.array(y)

X_train, y_train = create_sequences(train_df)
X_test, y_test = create_sequences(test_df)

print(X_train.shape)
print(y_train.shape)
print(X_test.shape)
print(y_test.shape)

import matplotlib.pyplot as plt

engine1 = train_df[train_df.engine_id==1]

plt.plot(engine1["cycle"], engine1["RUL"])
plt.title("RUL degradation curve")
plt.xlabel("cycle")
plt.ylabel("RUL")
plt.show()

import torch

X_train_t = torch.tensor(X_train).float()
y_train_t = torch.tensor(y_train).float()

X_test_t = torch.tensor(X_test).float()
y_test_t = torch.tensor(y_test).float()

from torch.utils.data import TensorDataset, DataLoader

train_dataset = TensorDataset(X_train_t, y_train_t)
test_dataset = TensorDataset(X_test_t, y_test_t)

batch_size = 64

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

import torch.nn as nn

class LSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

model = LSTM(
    input_dim=len(features),
    hidden_dim=32,
    num_layers=2,
    dropout=0.3
)

loss_fn = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 30

for epoch in range(epochs):

    total_loss = 0

    for xb,yb in train_loader:

        pred = model(xb).squeeze()

        loss = loss_fn(pred,yb)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch+1}",
        total_loss/len(train_loader)
    )