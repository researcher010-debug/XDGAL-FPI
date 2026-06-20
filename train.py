import os
import torch
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
import pandas as pd
from torch_optimizer import Ranger

from dataset import FacialParalysisDataset
from model import HeteroGATClassifier


def train():

    DATASET_PATH = "Data/processed"

    BATCH_SIZE = 8
    EPOCHS = 50
    LEARNING_RATE = 1e-4

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Using Device: {device}")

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
        root_dir=DATASET_PATH,
        transform=transform
    )

    print(f"Total Samples : {len(dataset)}")

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    model = HeteroGATClassifier().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = Ranger(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-5
    )

    edge_index = torch.tensor(
        [
            [0, 0, 1, 1, 2, 2],
            [1, 2, 0, 2, 0, 1]
        ],
        dtype=torch.long
    ).to(device)

    best_accuracy = 0.0

    os.makedirs(
        "saved_models",
        exist_ok=True
    )
    
    os.makedirs("results", exist_ok=True)
    
    history = []
    for epoch in range(EPOCHS):

        model.train()

        train_loss = 0.0

        for eye, eyebrow, mouth, labels in train_loader:

            eye = eye.to(device)
            eyebrow = eyebrow.to(device)
            mouth = mouth.to(device)

            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(
                eye,
                eyebrow,
                mouth,
                edge_index
            )

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            train_loss += loss.item()

        model.eval()

        y_true = []
        y_pred = []

        val_loss = 0.0

        with torch.no_grad():

            for eye, eyebrow, mouth, labels in val_loader:

                eye = eye.to(device)
                eyebrow = eyebrow.to(device)
                mouth = mouth.to(device)

                labels = labels.to(device)

                outputs = model(
                    eye,
                    eyebrow,
                    mouth,
                    edge_index
                )

                loss = criterion(
                    outputs,
                    labels
                )

                val_loss += loss.item()

                predictions = torch.argmax(
                    outputs,
                    dim=1
                )

                y_true.extend(
                    labels.cpu().numpy()
                )

                y_pred.extend(
                    predictions.cpu().numpy()
                )

        accuracy = accuracy_score(
            y_true,
            y_pred
        )

        precision = precision_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0
        )

        avg_train_loss = (
            train_loss /
            len(train_loader)
        )

        avg_val_loss = (
            val_loss /
            len(val_loader)
        )
        history.append({
            "Epoch": epoch + 1,
            "Train Loss": avg_train_loss,
            "Validation Loss": avg_val_loss,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        })

        pd.DataFrame(history).to_csv(
            os.path.join(
                "results",
                "history.csv"
            ),
            index=False
        )
        print(
            f"Epoch [{epoch+1}/{EPOCHS}] | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Accuracy: {accuracy:.4f} | "
            f"Precision: {precision:.4f} | "
            f"Recall: {recall:.4f} | "
            f"F1: {f1:.4f}"
        )

        if accuracy > best_accuracy:

            best_accuracy = accuracy

            torch.save(
                model.state_dict(),
                os.path.join(
                    "saved_models",
                    "best_model.pth"
                )
            )

            print(
                f"Best Model Saved "
                f"(Accuracy={accuracy:.4f})"
            )

    torch.save(
        model.state_dict(),
        os.path.join(
            "saved_models",
            "final_model.pth"
        )
    )

    print("\nTraining Completed")
    print(f"Best Accuracy : {best_accuracy:.4f}")


if __name__ == "__main__":
    train()