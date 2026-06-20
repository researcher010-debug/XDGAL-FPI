import os
import cv2
import numpy as np
from tqdm import tqdm

SOURCE_DIR = "Data/source"
OUTPUT_DIR = "Data/processed"

IMAGE_SIZE = (224, 224)

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

eye_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_eye.xml"
)


def align_face(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    if len(faces) == 0:
        return cv2.resize(image, IMAGE_SIZE)

    x, y, w, h = faces[0]

    face = image[y:y+h, x:x+w]
    face_gray = gray[y:y+h, x:x+w]

    eyes = eye_detector.detectMultiScale(face_gray)

    if len(eyes) < 2:
        return cv2.resize(face, IMAGE_SIZE)

    eyes = sorted(eyes, key=lambda e: e[0])

    left_eye = eyes[0]
    right_eye = eyes[1]

    lx = left_eye[0] + left_eye[2] // 2
    ly = left_eye[1] + left_eye[3] // 2

    rx = right_eye[0] + right_eye[2] // 2
    ry = right_eye[1] + right_eye[3] // 2

    angle = np.degrees(
        np.arctan2(ry - ly, rx - lx)
    )

    center = (w // 2, h // 2)

    rotation_matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    aligned_face = cv2.warpAffine(
        face,
        rotation_matrix,
        (w, h)
    )

    return cv2.resize(aligned_face, IMAGE_SIZE)


def apply_clahe(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l_channel = clahe.apply(l_channel)

    enhanced_lab = cv2.merge(
        (l_channel, a_channel, b_channel)
    )

    return cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR
    )


def remove_noise(image):
    return cv2.fastNlMeansDenoisingColored(
        image,
        None,
        10,
        10,
        7,
        21
    )


def normalize_image(image):
    image = image.astype(np.float32) / 255.0
    image = (image * 255).astype(np.uint8)
    return image


def augment_images(image):
    augmented_images = []

    augmented_images.append(
        ("original", image)
    )

    augmented_images.append(
        ("flip", cv2.flip(image, 1))
    )

    bright = cv2.convertScaleAbs(
        image,
        alpha=1.2,
        beta=20
    )

    augmented_images.append(
        ("bright", bright)
    )

    dark = cv2.convertScaleAbs(
        image,
        alpha=0.8,
        beta=-20
    )

    augmented_images.append(
        ("dark", dark)
    )

    h, w = image.shape[:2]

    matrix = cv2.getRotationMatrix2D(
        (w // 2, h // 2),
        10,
        1.0
    )

    rotated_plus = cv2.warpAffine(
        image,
        matrix,
        (w, h)
    )

    augmented_images.append(
        ("rotate_10", rotated_plus)
    )

    matrix = cv2.getRotationMatrix2D(
        (w // 2, h // 2),
        -10,
        1.0
    )

    rotated_minus = cv2.warpAffine(
        image,
        matrix,
        (w, h)
    )

    augmented_images.append(
        ("rotate_minus_10", rotated_minus)
    )

    return augmented_images


def preprocess_image(image_path):
    image = cv2.imread(image_path)

    if image is None:
        return []

    image = align_face(image)
    image = apply_clahe(image)
    image = remove_noise(image)
    image = normalize_image(image)

    return augment_images(image)


def process_dataset():
    for root, _, files in os.walk(SOURCE_DIR):

        relative_path = os.path.relpath(
            root,
            SOURCE_DIR
        )

        output_folder = os.path.join(
            OUTPUT_DIR,
            relative_path
        )

        os.makedirs(
            output_folder,
            exist_ok=True
        )

        image_files = [
            file for file in files
            if file.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp")
            )
        ]

        for file in tqdm(
            image_files,
            desc=relative_path
        ):

            image_path = os.path.join(
                root,
                file
            )

            processed_images = preprocess_image(
                image_path
            )

            filename = os.path.splitext(file)[0]

            for aug_name, aug_image in processed_images:

                save_path = os.path.join(
                    output_folder,
                    f"{filename}_{aug_name}.jpg"
                )

                cv2.imwrite(
                    save_path,
                    aug_image
                )

    print("\nImage preprocessing completed successfully.")
    print(f"Processed images saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    process_dataset()