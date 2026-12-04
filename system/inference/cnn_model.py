import torch
import torch.nn as nn

class CNN1(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(128, 8, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(8, 8, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.AdaptiveAvgPool1d(1)
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(8, num_classes)
        )

    def forward(self, x):
        x = x.permute(0,2,1)
        x = self.features(x)
        x = x.squeeze(-1)
        x = self.classifier(x)
        return x

class CNN(nn.Module):


    def __init__(self, num_classes, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(128,64,kernel_size=5,padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64,128,kernel_size=5,padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(128,256,kernel_size=3,padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1)
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256,num_classes)
        )

    def forward(self,x):
        x=x.permute(0,2,1)
        x=self.features(x)
        x=x.squeeze(-1)
        x=self.classifier(x)
        return x


class CNNEnhanced(nn.Module):


    def __init__(self, num_classes, dropout=0.30):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Conv1d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.features(x).squeeze(-1)
        return self.classifier(x)


class _ResidualBlock(nn.Module):


    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(x + self.layers(x))


class CNNEnhancedV2(nn.Module):


    def __init__(self, num_classes, dropout=0.35):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(128, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(192),
            nn.GELU(),
        )
        self.block1 = _ResidualBlock(192)
        self.downsample = nn.Sequential(
            nn.MaxPool1d(2),
            nn.Conv1d(192, 320, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(320),
            nn.GELU(),
        )
        self.block2 = _ResidualBlock(320)
        self.average_pool = nn.AdaptiveAvgPool1d(1)
        self.maximum_pool = nn.AdaptiveMaxPool1d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(640, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.block1(self.stem(x))
        x = self.block2(self.downsample(x))
        x = torch.cat([self.average_pool(x), self.maximum_pool(x)], dim=1).squeeze(-1)
        return self.classifier(x)


class CNNEnhancedV3(nn.Module):


    def __init__(self, num_classes, dropout=0.25):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(128, 160, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(160),
            nn.GELU(),
            nn.Conv1d(160, 192, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(192, 320, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm1d(320),
            nn.GELU(),
            nn.Conv1d(320, 320, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(320),
            nn.GELU(),
        )
        self.attention = nn.Sequential(
            nn.Conv1d(320, 96, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(96, 1, kernel_size=1),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(960, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x.permute(0, 2, 1))
        weights = torch.softmax(self.attention(x), dim=-1)
        learned = (x * weights).sum(dim=-1)
        average = x.mean(dim=-1)
        maximum = x.amax(dim=-1)
        return self.classifier(torch.cat([learned, average, maximum], dim=1))


class PacketGRUCNN(nn.Module):


    def __init__(self, num_classes, dropout=0.30):
        super().__init__()
        self.packet_encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(96),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.sequence_encoder = nn.GRU(
            input_size=96, hidden_size=128, num_layers=2, batch_first=True,
            bidirectional=True, dropout=dropout,
        )
        self.attention = nn.Sequential(
            nn.Linear(256, 96), nn.GELU(), nn.Linear(96, 1),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(768, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        batch, packets, byte_count = x.shape
        encoded = self.packet_encoder(x.reshape(batch * packets, 1, byte_count)).squeeze(-1)
        encoded = encoded.reshape(batch, packets, -1)
        sequence, _ = self.sequence_encoder(encoded)
        weights = torch.softmax(self.attention(sequence).transpose(1, 2), dim=-1)
        attended = torch.bmm(weights, sequence).squeeze(1)
        average = sequence.mean(dim=1)
        maximum = sequence.amax(dim=1)
        return self.classifier(torch.cat([attended, average, maximum], dim=1))


def build_cnn(architecture, num_classes, dropout=0.5):

    if architecture == "small":
        return CNN1(num_classes)
    if architecture == "full":
        return CNN(num_classes, dropout=dropout)
    if architecture == "enhanced":
        return CNNEnhanced(num_classes, dropout=dropout)
    if architecture == "enhanced_v2":
        return CNNEnhancedV2(num_classes, dropout=dropout)
    if architecture == "enhanced_v3":
        return CNNEnhancedV3(num_classes, dropout=dropout)
    if architecture == "packet_gru":
        return PacketGRUCNN(num_classes, dropout=dropout)
    raise ValueError("Unknown CNN architecture: {}".format(architecture))
