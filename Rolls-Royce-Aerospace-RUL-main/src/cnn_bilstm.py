import torch.nn as nn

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

            nn.ReLU(),
            nn.Dropout(0.3)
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