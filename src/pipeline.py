"""
pipeline.py — Final Entry Point
Usage:
    python src/pipeline.py --image_dir dataset/belt_crops/val --output_dir outputs_final
"""

import argparse
import os

# 👉 Choose which model to run
# change import based on what you want
from detect_anomaly_gray import run as run_gray
from detect_anomaly import run as run_rgb, load_model as load_rgb_model
from detect_anomaly_hybrid import run as run_hybrid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Belt Damage Detection Pipeline")

    parser.add_argument("--image_dir", required=True, help="Input image folder")
    parser.add_argument("--output_dir", required=True, help="Output folder")
    parser.add_argument("--mode", default="gray", choices=["rgb", "gray", "hybrid"],
                        help="Which model to use")

    args = parser.parse_args()

    print("\n🚀 Running Pipeline")
    print("Mode:", args.mode)
    print("Input:", args.image_dir)
    print("Output:", args.output_dir)

    os.makedirs(args.output_dir, exist_ok=True)

    # -------------------------------
    # SELECT MODEL
    # -------------------------------
    if args.mode == "rgb":
        load_rgb_model()   
        run_rgb(args.image_dir, args.output_dir)
    elif args.mode == "gray":
        run_gray(args.image_dir, args.output_dir)

    elif args.mode == "hybrid":
        run_hybrid(args.image_dir, args.output_dir)

    print("\n✅ Pipeline Finished Successfully")