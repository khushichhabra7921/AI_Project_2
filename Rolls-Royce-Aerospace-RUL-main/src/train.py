import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def train_model(
    model,
    X_train,
    y_train,
    epochs=30,
    batch_size=64
):

    X_train_t = torch.tensor(X_train).float()
    y_train_t = torch.tensor(y_train).float()

    dataset = TensorDataset(
        X_train_t,
        y_train_t
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True
    )

    loss_fn = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    for epoch in range(epochs):

        total_loss=0

        for xb,yb in loader:

            pred = model(xb).squeeze()

            loss = loss_fn(pred,yb)

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch+1}",
            total_loss/len(loader)
        )

    return model

