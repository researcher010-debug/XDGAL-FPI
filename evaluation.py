import os
import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from torchvision import transforms
from torch.utils.data import DataLoader, random_split

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)

from sklearn.preprocessing import label_binarize

from dataset import FacialParalysisDataset
from model import HeteroGATClassifier


RESULT_DIR = "results"
MODEL_PATH = "saved_models/best_model.pth"

os.makedirs(RESULT_DIR, exist_ok=True)


CLASS_NAMES = [
    "Mild",
    "Moderate",
    "Moderately Severe",
    "Severe"
]


def get_predictions(model, loader, edge_index, device):

    model.eval()

    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():

        for eye, eyebrow, mouth, labels in loader:

            eye = eye.to(device)
            eyebrow = eyebrow.to(device)
            mouth = mouth.to(device)

            outputs = model(
                eye,
                eyebrow,
                mouth,
                edge_index
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            y_true.extend(
                labels.numpy()
            )

            y_pred.extend(
                predictions.cpu().numpy()
            )

            y_prob.extend(
                probabilities.cpu().numpy()
            )

    return (
        np.array(y_true),
        np.array(y_pred),
        np.array(y_prob)
    )


def plot_confusion_matrix(
        y_true,
        y_pred,
        filename
):

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULT_DIR,
            filename
        ),
        dpi=300
    )

    plt.close()


def plot_roc_curve(
        y_true,
        y_prob,
        filename
):

    y_true_bin = label_binarize(
        y_true,
        classes=[0, 1, 2, 3]
    )

    plt.figure(figsize=(8, 6))

    for i in range(4):

        fpr, tpr, _ = roc_curve(
            y_true_bin[:, i],
            y_prob[:, i]
        )

        roc_auc = auc(
            fpr,
            tpr
        )

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{CLASS_NAMES[i]} (AUC={roc_auc:.3f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULT_DIR,
            filename
        ),
        dpi=300
    )

    plt.close()


def plot_pr_curve(
        y_true,
        y_prob,
        filename
):

    y_true_bin = label_binarize(
        y_true,
        classes=[0, 1, 2, 3]
    )

    plt.figure(figsize=(8, 6))

    for i in range(4):

        precision, recall, _ = precision_recall_curve(
            y_true_bin[:, i],
            y_prob[:, i]
        )

        ap = average_precision_score(
            y_true_bin[:, i],
            y_prob[:, i]
        )

        plt.plot(
            recall,
            precision,
            linewidth=2,
            label=f"{CLASS_NAMES[i]} (AP={ap:.3f})"
        )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision Recall Curve")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULT_DIR,
            filename
        ),
        dpi=300
    )

    plt.close()


def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    dataset = FacialParalysisDataset(
        root_dir="Data/processed",
        transform=transform
    )

    train_size = int(
        0.8 * len(dataset)
    )

    test_size = len(dataset) - train_size

    train_dataset, test_dataset = random_split(
        dataset,
        [train_size, test_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False
    )

    edge_index = torch.tensor(
        [
            [0, 0, 1, 1, 2, 2],
            [1, 2, 0, 2, 0, 1]
        ],
        dtype=torch.long
    ).to(device)

    model = HeteroGATClassifier()

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device
        )
    )

    model.to(device)

    print("Evaluating Train Set...")

    train_true, train_pred, train_prob = \
        get_predictions(
            model,
            train_loader,
            edge_index,
            device
        )

    plot_confusion_matrix(
        train_true,
        train_pred,
        "train_confusion_matrix.png"
    )

    plot_roc_curve(
        train_true,
        train_prob,
        "train_roc_curve.png"
    )

    plot_pr_curve(
        train_true,
        train_prob,
        "train_pr_curve.png"
    )

    print("Evaluating Test Set...")

    test_true, test_pred, test_prob = \
        get_predictions(
            model,
            test_loader,
            edge_index,
            device
        )

    plot_confusion_matrix(
        test_true,
        test_pred,
        "test_confusion_matrix.png"
    )

    plot_roc_curve(
        test_true,
        test_prob,
        "test_roc_curve.png"
    )

    plot_pr_curve(
        test_true,
        test_prob,
        "test_pr_curve.png"
    )

    print("\nSaved Files:")

    print("train_confusion_matrix.png")
    print("train_roc_curve.png")
    print("train_pr_curve.png")

    print("test_confusion_matrix.png")
    print("test_roc_curve.png")
    print("test_pr_curve.png")


if __name__ == "__main__":
    main()