import os
import pandas as pd
import matplotlib.pyplot as plt

import cv2
import torch
import numpy as np
from PIL import Image
import matplotlib.cm as cm
from torchvision import transforms

from model import HeteroGATClassifier

MODEL_PATH = "saved_models/best_model.pth"
DATASET_PATH = "Data/processed"
OUTPUT_PATH = "results/gradcam"


RESULTS_DIR = "results"
HISTORY_CSV = os.path.join(RESULTS_DIR, "history.csv")

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.activations = None
        self.gradients = None

        target_layer.register_forward_hook(
            self.forward_hook
        )

        target_layer.register_full_backward_hook(
            self.backward_hook
        )

    def forward_hook(
            self,
            module,
            input,
            output
    ):
        self.activations = output

    def backward_hook(
            self,
            module,
            grad_input,
            grad_output
    ):
        self.gradients = grad_output[0]

    def generate(
            self,
            image_tensor
    ):

        self.model.zero_grad()

        features = self.model.encoder.backbone.forward_features(
            image_tensor
        )

        features = self.model.encoder.backbone.norm(
            features
        )

        pooled = features.mean(dim=1)

        logits = (
            self.model.encoder.residual(
                pooled
            ) + pooled
        )

        class_idx = logits.argmax(dim=1)

        score = logits[
            0,
            class_idx
        ]

        score.backward()

        activations = self.activations
        gradients = self.gradients

        weights = gradients.mean(
            dim=1,
            keepdim=True
        )

        cam = (
            weights *
            activations
        ).sum(
            dim=2
        )

        cam = torch.relu(cam)

        cam = cam.squeeze()

        cam = cam.detach().cpu().numpy()

        cam = (
            cam - cam.min()
        ) / (
            cam.max() - cam.min() + 1e-8
        )

        return cam

def create_gradcam_image(
        image_path,
        gradcam,
        save_path,
        device
):

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    image = Image.open(
        image_path
    ).convert("RGB")

    image_tensor = transform(
        image
    ).unsqueeze(0).to(device)

    cam = gradcam.generate(
        image_tensor
    )

    original = np.array(
        image.resize((256, 256))
    )

    cam = cv2.resize(
        cam,
        (256, 256)
    )

    heatmap = (
        cm.jet(cam)[:, :, :3] * 255
    ).astype(np.uint8)

    overlay = cv2.addWeighted(
        original,
        0.6,
        heatmap,
        0.4,
        0
    )

    os.makedirs(
        os.path.dirname(save_path),
        exist_ok=True
    )

    cv2.imwrite(
        save_path,
        cv2.cvtColor(
            overlay,
            cv2.COLOR_RGB2BGR
        )
    )
    

        
def plot_loss_curve(df):

    plt.figure(figsize=(8, 6))

    plt.plot(
        df["Epoch"],
        df["Train Loss"],
        marker="o",
        linewidth=2,
        label="Train Loss"
    )

    plt.plot(
        df["Epoch"],
        df["Validation Loss"],
        marker="s",
        linewidth=2,
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "loss_curve.png"
        ),
        dpi=300
    )

    plt.close()


def plot_accuracy_curve(df):

    plt.figure(figsize=(8, 6))

    plt.plot(
        df["Epoch"],
        df["Accuracy"],
        marker="o",
        linewidth=2
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curve")
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "accuracy_curve.png"
        ),
        dpi=300
    )

    plt.close()


def plot_metrics_curve(df):

    plt.figure(figsize=(8, 6))

    plt.plot(
        df["Epoch"],
        df["Precision"],
        marker="o",
        linewidth=2,
        label="Precision"
    )

    plt.plot(
        df["Epoch"],
        df["Recall"],
        marker="s",
        linewidth=2,
        label="Recall"
    )

    plt.plot(
        df["Epoch"],
        df["F1 Score"],
        marker="^",
        linewidth=2,
        label="F1 Score"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title("Precision Recall F1 Score")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "metrics_curve.png"
        ),
        dpi=300
    )

    plt.close()


def plot_all():

    if not os.path.exists(HISTORY_CSV):
        print(f"History file not found: {HISTORY_CSV}")
        return

    df = pd.read_csv(HISTORY_CSV)

    plot_loss_curve(df)
    plot_accuracy_curve(df)
    plot_metrics_curve(df)

    print("\nPlots saved successfully:")
    print("results/loss_curve.png")
    print("results/accuracy_curve.png")
    print("results/metrics_curve.png")


if __name__ == "__main__":
    plot_all()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = HeteroGATClassifier()

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device
        )
    )

    model.to(device)
    model.eval()

    target_layer = (
        model.encoder
             .backbone
             .layers[-1]
             .blocks[-1]
             .norm2
    )

    gradcam = GradCAM(
        model,
        target_layer
    )

    for root, dirs, files in os.walk(DATASET_PATH):

        image_files = sorted([
            f for f in files
            if f.lower().endswith(
                (
                    ".jpg",
                    ".jpeg",
                    ".png",
                    ".bmp"
                )
            )
        ])

        if len(image_files) == 0:
            continue

        selected_files = image_files[:10]

        relative_folder = os.path.relpath(
            root,
            DATASET_PATH
        )

        for image_file in selected_files:

            image_path = os.path.join(
                root,
                image_file
            )

            save_folder = os.path.join(
                OUTPUT_PATH,
                relative_folder
            )

            save_name = (
                os.path.splitext(
                    image_file
                )[0]
                + "_gradcam.png"
            )

            save_path = os.path.join(
                save_folder,
                save_name
            )

            try:

                create_gradcam_image(
                    image_path=image_path,
                    gradcam=gradcam,
                    save_path=save_path,
                    device=device
                )

                print(
                    f"Saved: {save_path}"
                )

            except Exception as e:

                print(
                    f"Failed: {image_path}"
                )
                print(e)

    print("\nGradCAM generation completed.")