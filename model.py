import torch
import torch.nn as nn
import timm

from torch_geometric.nn import GATConv
from torch_geometric.nn import global_mean_pool


class ResidualSwinV2(nn.Module):

    def __init__(self):
        super().__init__()

        self.backbone = timm.create_model(
            "swinv2_tiny_window8_256",
            pretrained=True,
            num_classes=0
        )

        feature_dim = self.backbone.num_features

        self.residual = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(feature_dim, feature_dim)
        )

    def forward(self, x):

        features = self.backbone(x)

        residual = self.residual(features)

        return features + residual


class HeteroGATClassifier(nn.Module):

    def __init__(
            self,
            feature_dim=768,
            hidden_dim=256,
            num_classes=4
    ):
        super().__init__()

        self.encoder = ResidualSwinV2()

        self.gat1 = GATConv(
            feature_dim,
            hidden_dim,
            heads=4,
            concat=True
        )

        self.gat2 = GATConv(
            hidden_dim * 4,
            hidden_dim,
            heads=1
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(
            self,
            eye,
            eyebrow,
            mouth,
            edge_index
    ):

        eye_feat = self.encoder(eye)
        eyebrow_feat = self.encoder(eyebrow)
        mouth_feat = self.encoder(mouth)

        node_features = torch.stack(
            [
                eye_feat,
                eyebrow_feat,
                mouth_feat
            ],
            dim=1
        )

        batch_size = node_features.shape[0]

        outputs = []

        for i in range(batch_size):

            x = node_features[i]

            x = self.gat1(
                x,
                edge_index
            )

            x = torch.relu(x)

            x = self.gat2(
                x,
                edge_index
            )

            graph_embedding = x.mean(
                dim=0
            )

            outputs.append(
                graph_embedding
            )

        outputs = torch.stack(outputs)

        return self.classifier(outputs)