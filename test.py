import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO batch inference script")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to YOLO model (.pt)",
    )
    parser.add_argument(
        "--img_dir",
        type=str,
        required=True,
        help="Directory containing images to predict",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        required=True,
        help="Directory to save prediction results",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    model = YOLO(args.model)

    img_dir = Path(args.img_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # ① 先定义 image_paths
    image_paths = sorted(
        p for p in img_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    )

    if not image_paths:
        raise RuntimeError(f"No images found in {img_dir}")

    # ② 再使用 image_paths
    BATCH_SIZE = 32

    for i in range(0, len(image_paths), BATCH_SIZE):
        batch = image_paths[i:i + BATCH_SIZE]
        results = model(batch)

        for img_path, result in zip(batch, results):
            result.save(filename=str(save_dir / img_path.name))

        print(f"Processed {min(i + BATCH_SIZE, len(image_paths))}/{len(image_paths)}")

    print("Inference finished.")



if __name__ == "__main__":
    main()
