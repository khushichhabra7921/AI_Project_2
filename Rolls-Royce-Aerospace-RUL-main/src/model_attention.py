import torch
import torch.nn as nn
import torch.nn.functional as F

class Attention(nn.Module):

    def __init__(self, hidden_dim):

        super().__init__()

        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, x):

        weights = F.softmax(
            self.attn(x),
            dim=1
        )

        context = torch.sum(
            weights * x,
            dim=1
        )

        return context

class BiLSTM_Attention(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim=64,
        num_layers=2,
        dropout=0.3
    ):

        super().__init__()

        self.lstm = nn.LSTM(

            input_size=input_dim,

            hidden_size=hidden_dim,

            num_layers=num_layers,

            dropout=dropout,

            bidirectional=True,

            batch_first=True
        )

        self.dropout = nn.Dropout(0.3)

        self.attention = Attention(
            hidden_dim * 2
        )

        self.fc = nn.Linear(
            hidden_dim * 2,
            1
        )

    def forward(self,x):

        out,_ = self.lstm(x)

        out = self.dropout(out)

        context = self.attention(out)

        return self.fc(context)