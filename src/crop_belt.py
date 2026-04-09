# Image → YOLO → bbox → crop → save



import os
import cv2
from ultralytics import YOLO

# Load trained ROI model
model = YOLO("models/roi_model.pt")


def crop_and_save(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for file in os.listdir(input_dir):
        image_path = os.path.join(input_dir, file)

        # skip non-images
        if not file.endswith((".jpg", ".png", ".jpeg")):
            continue

        img = cv2.imread(image_path)

        # Run YOLO
        results = model(img)

        for r in results:
            for i, box in enumerate(r.boxes.xyxy):
                x1, y1, x2, y2 = map(int, box)

                crop = img[y1:y2, x1:x2]

                # Save cropped image
                save_path = os.path.join(output_dir, file)
                cv2.imwrite(save_path, crop)


def main():
    # TRAIN SET
    crop_and_save(
        "dataset/images/train",
        "dataset/belt_crops/train"
    )

    # VAL SET
    crop_and_save(
        "dataset/images/val",
        "dataset/belt_crops/val"
    )


if __name__ == "__main__":
    main()