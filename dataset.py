import os
import cv2
import torch

from torch.utils.data import Dataset


LABEL_MAP = {
    "Mild": 0,
    "Moderate": 1,
    "Moderately_Severe": 2,
    "Severe": 3
}


class FacialParalysisDataset(Dataset):

    def __init__(
            self,
            root_dir,
            transform=None
    ):

        self.root_dir = root_dir
        self.transform = transform

        self.samples = []

        self.collect_samples()

    def collect_samples(self):

        eye_root = os.path.join(
            self.root_dir,
            "Eye"
        )

        for severity in os.listdir(
                eye_root):

            eye_folder = os.path.join(
                eye_root,
                severity
            )

            for file in os.listdir(
                    eye_folder):

                if "_eye" not in file.lower():
                    continue

                patient_id = file.lower().split(
                    "_eye"
                )[0]

                eye_path = os.path.join(
                    eye_folder,
                    file
                )

                eyebrow_path = self.find_file(
                    "Eyebrow",
                    severity,
                    patient_id,
                    "eyebrow"
                )

                mouth_path = self.find_file(
                    "Mouth",
                    severity,
                    patient_id,
                    "mouth"
                )

                if eyebrow_path and mouth_path:

                    self.samples.append(
                        (
                            eye_path,
                            eyebrow_path,
                            mouth_path,
                            LABEL_MAP[severity]
                        )
                    )

    def find_file(
            self,
            region,
            severity,
            pid,
            keyword
    ):

        folder = os.path.join(
            self.root_dir,
            region,
            severity
        )

        for f in os.listdir(folder):

            if f.lower().startswith(pid):

                if keyword in f.lower():

                    return os.path.join(
                        folder,
                        f
                    )

        return None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        eye_path, eyebrow_path, mouth_path, label = \
            self.samples[idx]

        eye = cv2.imread(eye_path)
        eyebrow = cv2.imread(eyebrow_path)
        mouth = cv2.imread(mouth_path)

        eye = cv2.cvtColor(
            eye,
            cv2.COLOR_BGR2RGB
        )

        eyebrow = cv2.cvtColor(
            eyebrow,
            cv2.COLOR_BGR2RGB
        )

        mouth = cv2.cvtColor(
            mouth,
            cv2.COLOR_BGR2RGB
        )

        if self.transform:
            eye = self.transform(eye)
            eyebrow = self.transform(eyebrow)
            mouth = self.transform(mouth)

        return (
            eye,
            eyebrow,
            mouth,
            torch.tensor(label)
        )