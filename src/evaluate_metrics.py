import os
import json
import numpy as np


# -------------------------------
# IoU
# -------------------------------
def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    union = area1 + area2 - inter + 1e-8
    return inter / union


# -------------------------------
# GREEDY MATCHING
# -------------------------------
def match_boxes(pred_boxes, gt_boxes):
    matches = []
    used_pred = set()
    used_gt = set()

    for _ in range(min(len(pred_boxes), len(gt_boxes))):
        best_iou = 0
        best_pair = (-1, -1)

        for i, p in enumerate(pred_boxes):
            if i in used_pred:
                continue
            for j, g in enumerate(gt_boxes):
                if j in used_gt:
                    continue

                iou = compute_iou(p, g)
                if iou > best_iou:
                    best_iou = iou
                    best_pair = (i, j)

        if best_pair == (-1, -1):
            break

        i, j = best_pair
        matches.append((i, j, best_iou))
        used_pred.add(i)
        used_gt.add(j)

    return matches


# -------------------------------
# EXTRACT BOXES (ROBUST)
# -------------------------------
def extract_boxes(data):
    boxes = []

    # {"boxes": [[...]]}
    if isinstance(data, dict) and "boxes" in data:
        return data["boxes"]

    # {"1": {"bbox_coordinates": [...]}}
    if isinstance(data, dict):
        for v in data.values():
            if isinstance(v, dict):
                if "bbox_coordinates" in v:
                    boxes.append(v["bbox_coordinates"])
                elif "bbox" in v:
                    boxes.append(v["bbox"])

    # [[...]]
    if isinstance(data, list):
        return data

    return boxes


# -------------------------------
# FIND MATCHING GT FILE
# -------------------------------
def find_matching_gt(file, gt_files):
    # exact match
    if file in gt_files:
        return file

    # try partial match (important fix)
    base = file.split(".")[0]
    for g in gt_files:
        if base in g:
            return g

    return None


# -------------------------------
# F1
# -------------------------------
def compute_f1(pred_boxes, gt_boxes, iou_thresh):
    matches = match_boxes(pred_boxes, gt_boxes)

    TP = sum(1 for _, _, iou in matches if iou >= iou_thresh)
    FP = len(pred_boxes) - TP
    FN = len(gt_boxes) - TP

    precision = TP / (TP + FP + 1e-8)
    recall    = TP / (TP + FN + 1e-8)

    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    return precision, recall, f1


# -------------------------------
# MAIN EVALUATION
# -------------------------------
def evaluate(pred_dir, gt_dir, save_path):
    print("\n==============================")
    print(f"Evaluating: {pred_dir}")
    print("==============================")

    thresholds = np.arange(0.5, 1.0, 0.05)
    all_results = {str(t): {"precision": 0, "recall": 0, "f1": 0} for t in thresholds}

    if not os.path.exists(pred_dir):
        print("❌ Prediction folder missing")
        return

    if not os.path.exists(gt_dir):
        print("❌ GT folder missing")
        return

    pred_files = [f for f in os.listdir(pred_dir) if f.endswith(".json")]
    gt_files   = [f for f in os.listdir(gt_dir) if f.endswith(".json")]

    print("Pred files:", len(pred_files))
    print("GT files:", len(gt_files))

    count = 0

    for file in pred_files:
        pred_path = os.path.join(pred_dir, file)

        gt_match = find_matching_gt(file, gt_files)

        if gt_match is None:
            print(f"⚠️ No GT match for: {file}")
            continue

        gt_path = os.path.join(gt_dir, gt_match)

        print(f"\n✔ Matching: {file} ↔ {gt_match}")

        try:
            with open(pred_path) as f:
                pred_data = json.load(f)

            with open(gt_path) as f:
                gt_data = json.load(f)

        except Exception as e:
            print("❌ Read error:", e)
            continue

        pred_boxes = extract_boxes(pred_data)
        gt_boxes   = extract_boxes(gt_data)

        print(f"Boxes → Pred: {len(pred_boxes)}, GT: {len(gt_boxes)}")

        if len(gt_boxes) == 0:
            continue

        for t in thresholds:
            p, r, f1 = compute_f1(pred_boxes, gt_boxes, t)

            all_results[str(t)]["precision"] += p
            all_results[str(t)]["recall"]    += r
            all_results[str(t)]["f1"]        += f1

        count += 1

    if count == 0:
        print("\n❌ No valid matches found!")
        return

    print(f"\n✅ Processed {count} files")

    for t in thresholds:
        all_results[str(t)]["precision"] /= count
        all_results[str(t)]["recall"]    /= count
        all_results[str(t)]["f1"]        /= count

    mf1 = np.mean([all_results[str(t)]["f1"] for t in thresholds])
    all_results["mF1@0.5-0.95"] = mf1

    with open(save_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n🎯 FINAL mF1:", mf1)
    print("Saved:", save_path)


# -------------------------------
# RUN
# -------------------------------
if __name__ == "__main__":

    GT_DIR = "ground_truth"

    evaluate("outputs", GT_DIR, "metrics_rgb.json")
    evaluate("outputs_gray", GT_DIR, "metrics_gray.json")
    