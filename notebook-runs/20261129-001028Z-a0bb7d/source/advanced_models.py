import torch
from torch import nn

BOARD_CHANNELS = 14
EXTRA_FEATURES = 11




class _BoardClassifier(nn.Module):

    def __init__(
        self,
        num_extra_features=EXTRA_FEATURES,
        num_classes=3,
        head_type="standard",
    ):
        super().__init__()
        self.num_extra_features = num_extra_features

        hidden_sizes = {
            "standard": (256,),
            "wide": (512,),
            "deep": (256, 256),
        }[head_type]

        input_size = 64 * 8 * 8 + num_extra_features
        layers = []

        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(input_size, hidden_size),
                nn.ReLU(),
            ])
            input_size = hidden_size

        layers.extend([
            nn.Dropout(0.3),
            nn.Linear(input_size, num_classes),
        ])

        self.classifier = nn.Sequential(*layers)

    def classify(self, feature_maps, extra_features):
        board_features = torch.flatten(feature_maps, start_dim=1)

        if self.num_extra_features > 0:

            board_features = torch.cat(
                [board_features, extra_features],
                dim=1
            )

        return self.classifier(board_features)


class OneBoardCNN(_BoardClassifier):

    def __init__(
        self,
        num_extra_features=EXTRA_FEATURES,
        num_classes=3,
        k=0,
        kernel_size=3,
        head_type="standard",
    ):
        super().__init__(num_extra_features, num_classes, head_type=head_type)

        layers = [
            nn.Conv2d(BOARD_CHANNELS*(k+1), 64, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU()
        ]

        for _ in range(4):
            layers.extend([
                nn.Conv2d(64, 64, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU()
            ])

        self.backbone = nn.Sequential(*layers)

    def forward(self, board, extra_features):
        feature_maps = self.backbone(board)
        return self.classify(feature_maps, extra_features)


class ResidualBlock(nn.Module):

    def __init__(self, channels=64, kernel_size=3):
        super().__init__()

        self.conv1 = nn.Conv2d(
            channels, channels, kernel_size=kernel_size, padding=kernel_size // 2, bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels)

        self.conv2 = nn.Conv2d(
            channels, channels, kernel_size=kernel_size, padding=kernel_size // 2, bias=False
        )
        self.bn2 = nn.BatchNorm2d(channels)

        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x

        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))

        return self.relu(y + residual)


class OneBoardResNet(_BoardClassifier):

    def __init__(
        self,
        num_extra_features=EXTRA_FEATURES,
        num_classes=3,
        k=0,
        kernel_size=3,
        head_type="standard",
    ):
        super().__init__(num_extra_features, num_classes, head_type=head_type)

        self.stem = nn.Sequential(
            nn.Conv2d(BOARD_CHANNELS*(k+1), 64, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        self.residual_blocks = nn.Sequential(
            ResidualBlock(64, kernel_size=kernel_size),
            ResidualBlock(64, kernel_size=kernel_size),
        )

    def forward(self, board, extra_features):
        feature_maps = self.stem(board)
        feature_maps = self.residual_blocks(feature_maps)
        return self.classify(feature_maps, extra_features)


