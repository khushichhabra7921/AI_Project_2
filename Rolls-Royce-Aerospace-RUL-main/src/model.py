import torch.nn as nn

class LSTM(nn.Module):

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
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim,1)

    def forward(self,x):

        out,_ = self.lstm(x)

        out = self.fc(out[:,-1,:])

        return out

class BiLSTM(nn.Module):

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

        self.fc = nn.Linear(
            hidden_dim*2,
            1
        )

    def forward(self,x):

        out,_ = self.lstm(x)

        out = self.fc(
            out[:,-1,:]
        )

        return out

class CNN_BiLSTM(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.cnn = nn.Sequential(

            nn.Conv1d(
                in_channels=input_dim,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.Conv1d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),
            nn.Dropout(0.3),
            nn.ReLU()
        )

        self.lstm = nn.LSTM(

            input_size=64,
            hidden_size=64,
            num_layers=2,
            dropout=0.3,
            bidirectional=True,
            batch_first=True
        )

        self.fc = nn.Linear(
            128,
            1
        )

    def forward(self,x):

        # (batch, time, features)

        x = x.transpose(1,2)

        # (batch, features, time)

        x = self.cnn(x)

        x = x.transpose(1,2)

        # (batch, time, channels)

        out,_ = self.lstm(x)

        out = self.fc(
            out[:,-1,:]
        )

        return out

class GRU(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim=64,
        num_layers=2,
        dropout=0.2
    ):

        super().__init__()

        self.gru = nn.GRU(

            input_size=input_dim,

            hidden_size=hidden_dim,

            num_layers=num_layers,

            dropout=dropout,

            batch_first=True
        )

        self.fc = nn.Linear(
            hidden_dim,
            1
        )

    def forward(self,x):

        out,_ = self.gru(x)

        out = self.fc(
            out[:,-1,:]
        )

        return out

class BiGRU(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_dim=64,
        num_layers=2,
        dropout=0.2
    ):

        super().__init__()

        self.gru = nn.GRU(

            input_size=input_dim,

            hidden_size=hidden_dim,

            num_layers=num_layers,

            dropout=dropout,

            bidirectional=True,

            batch_first=True
        )

        self.fc = nn.Linear(
            hidden_dim*2,
            1
        )

    def forward(self,x):

        out,_ = self.gru(x)

        out = self.fc(
            out[:,-1,:]
        )

        return out
