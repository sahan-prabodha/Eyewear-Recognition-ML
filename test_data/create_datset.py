import cv2
import numpy as np
import math
import csv

from pathlib import Path


HERE = Path(__file__).resolve().parent

INPUT_PATH = HERE / "test_dataset"
OUTPUT_PATH = HERE / "processed"
MODEL_PATH = HERE / "face_landmarker.task"

CLASSES = {
    "Normal": "NORMAL",
    "Regular_glasses": "REGULAR_GLASSES",
    "Sunglasses": "SUNGLASSES"
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

TURNS = (
    None,
    cv2.ROTATE_90_CLOCKWISE,
    cv2.ROTATE_90_COUNTERCLOCKWISE,
    cv2.ROTATE_180
)

MIN_FACE_WIDTH = 80


def make_detector():

    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Face Landmarker model not found: {MODEL_PATH}"
        )

    landmarker = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_buffer=MODEL_PATH.read_bytes()
            ),
            num_faces=10
        )
    )

    def detect(bgr):

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        result = landmarker.detect(
            mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )
        )

        h, w = bgr.shape[:2]

        return [
            np.array([(p.x * w, p.y * h) for p in face])
            for face in result.face_landmarks
        ]

    return detect, landmarker


def extract_eye_region(img, detect):

    reason = "no_face"

    for turn in TURNS:

        if turn is None:
            view = img
        else:
            view = cv2.rotate(img, turn)

        h, w = view.shape[:2]

        faces = detect(view)

        crops = []

        for pts in faces:

            a, b = sorted(
                (pts[33], pts[263]),
                key=lambda p: p[0]
            )

            mid = (a + b) / 2

            if pts[13][1] <= mid[1]:
                reason = "upside_down_or_sideways"
                continue

            face_width = np.linalg.norm(
                pts[454] - pts[234]
            )

            if face_width < MIN_FACE_WIDTH:
                reason = "face_too_small"
                continue

            angle = math.degrees(
                math.atan2(
                    b[1] - a[1],
                    b[0] - a[0]
                )
            )

            crop_width = np.linalg.norm(b - a) * 1.6

            matrix = cv2.getRotationMatrix2D(
                (float(mid[0]), float(mid[1])),
                angle,
                224 / crop_width
            )

            matrix[:, 2] += (
                112 - mid[0],
                48 - mid[1]
            )

            crop = cv2.warpAffine(
                view,
                matrix,
                (224, 96),
                borderMode=cv2.BORDER_REPLICATE
            )

            crop = cv2.cvtColor(
                crop,
                cv2.COLOR_BGR2GRAY
            )

            crops.append(crop)

        if len(crops) == 1:
            return crops[0], ""

        if len(crops) > 1:
            return None, "multiple_faces"

    return None, reason


def main():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Test dataset folder not found: {INPUT_PATH}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Face Landmarker model not found: {MODEL_PATH}"
        )

    if OUTPUT_PATH.exists() and any(OUTPUT_PATH.iterdir()):
        raise SystemExit(
            f"Output folder is not empty: {OUTPUT_PATH}\n"
            "Rename or empty it before running again."
        )

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    detect, landmarker = make_detector()

    processed_count = 0
    rejected_count = 0

    manifest_path = OUTPUT_PATH / "manifest.csv"

    try:

        with manifest_path.open(
                "w",
                newline="",
                encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "source",
                "class",
                "output",
                "status",
                "reason"
            ])

            for folder_name, class_name in CLASSES.items():

                class_input = INPUT_PATH / folder_name
                class_output = OUTPUT_PATH / class_name

                if not class_input.exists():
                    print(
                        f"Warning: Missing folder: {class_input}"
                    )
                    continue

                class_output.mkdir(
                    parents=True,
                    exist_ok=True
                )

                image_paths = sorted(
                    p for p in class_input.rglob("*")
                    if p.is_file()
                    and p.suffix.lower() in IMAGE_EXTS
                )

                print(
                    f"\nProcessing {class_name}: "
                    f"{len(image_paths)} images"
                )

                for index, image_path in enumerate(
                        image_paths, start=1
                ):

                    img = cv2.imdecode(
                        np.fromfile(image_path, np.uint8),
                        cv2.IMREAD_COLOR
                    )

                    if img is None:

                        rejected_count += 1

                        writer.writerow([
                            str(image_path),
                            class_name,
                            "",
                            "REJECTED",
                            "unreadable"
                        ])

                        continue

                    crop, reason = extract_eye_region(
                        img,
                        detect
                    )

                    if crop is None:

                        rejected_count += 1

                        writer.writerow([
                            str(image_path),
                            class_name,
                            "",
                            "REJECTED",
                            reason
                        ])

                        print(
                            f"Rejected: {image_path.name} "
                            f"({reason})"
                        )

                        continue

                    output_name = (
                        f"{index:04d}_{image_path.stem}.jpg"
                    )

                    output_file = (
                            class_output / output_name
                    )

                    success = cv2.imwrite(
                        str(output_file),
                        crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 95]
                    )

                    if not success:

                        rejected_count += 1

                        writer.writerow([
                            str(image_path),
                            class_name,
                            "",
                            "REJECTED",
                            "save_failed"
                        ])

                        continue

                    processed_count += 1

                    writer.writerow([
                        str(image_path),
                        class_name,
                        str(output_file),
                        "PROCESSED",
                        ""
                    ])

                    print(
                        f"{index}/{len(image_paths)} "
                        f"Processed: {image_path.name}"
                    )

    finally:
        landmarker.close()

    print("\n========== DATASET CREATION SUMMARY ==========")

    print(f"Successfully processed: {processed_count}")
    print(f"Rejected images: {rejected_count}")

    print(f"\nProcessed images saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
