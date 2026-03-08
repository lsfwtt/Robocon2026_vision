import argparse
from pathlib import Path
import cv2
from ultralytics import YOLO


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser("YOLO video inference (custom loop)")
    parser.add_argument("--model", type=str, required=True, help="Path to YOLO .pt model")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--save-dir", type=str, required=True, help="Directory to save results")

    # 可选参数
    parser.add_argument("--batch", type=int, default=16, help="Batch size for inference on frames")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (square)")
    parser.add_argument("--device", type=str, default=None, help="Device, e.g. '0' or 'cpu' (optional)")
    parser.add_argument("--save-txt", action="store_true", help="Save per-frame labels as YOLO txt")
    parser.add_argument("--save-video", action="store_true", help="Save annotated video (mp4)")
    return parser.parse_args()


def to_yolo_txt_line(cls_id, xyxy, w, h, conf=None):
    """
    xyxy: (x1,y1,x2,y2) in pixel coords
    w,h: image width/height
    returns YOLO-format line: cls xc yc bw bh (all normalized)
    """
    x1, y1, x2, y2 = xyxy
    # clamp
    x1 = max(0.0, min(float(x1), w - 1))
    y1 = max(0.0, min(float(y1), h - 1))
    x2 = max(0.0, min(float(x2), w - 1))
    y2 = max(0.0, min(float(y2), h - 1))

    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    xc = (x1 + x2) / 2.0 / w
    yc = (y1 + y2) / 2.0 / h

    # YOLO标签通常不带conf，这里保持标准格式
    return f"{int(cls_id)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"


def main():
    args = parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    labels_dir = save_dir / "labels"
    if args.save_txt:
        labels_dir.mkdir(parents=True, exist_ok=True)

    # 1) load model
    model = YOLO(args.model)

    # 2) open video
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 else -1

    # 3) video writer (optional)
    writer = None
    if args.save_video:
        out_path = save_dir / Path(args.video).name
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot open VideoWriter: {out_path}")

    batch_frames = []
    batch_indices = []
    frame_idx = 0

    def run_batch(frames, indices):
        """frames: list[np.ndarray BGR], indices: list[int]"""
        if not frames:
            return

        # 注意：ultralytics YOLO() 接收 list[np.ndarray] 直接推理
        results = model(
            frames,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            verbose=False,
        )

        for idx, frame_bgr, res in zip(indices, frames, results):
            # 画框可视化：用 res.plot() 会返回 BGR ndarray（已画框）
            if args.save_video and writer is not None:
                annotated = res.plot()  # BGR
                writer.write(annotated)

            # 保存txt：每帧一个文件（000001.txt）
            if args.save_txt:
                txt_path = labels_dir / f"{idx:06d}.txt"
                lines = []
                if res.boxes is not None and len(res.boxes) > 0:
                    # boxes.xyxy / boxes.cls
                    xyxy = res.boxes.xyxy.cpu().numpy()
                    cls = res.boxes.cls.cpu().numpy()
                    # conf 可用 res.boxes.conf.cpu().numpy()，标准YOLO标签一般不存
                    for c, b in zip(cls, xyxy):
                        lines.append(to_yolo_txt_line(c, b, width, height))
                txt_path.write_text("\n".join(lines), encoding="utf-8")

    # 4) main loop
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        batch_frames.append(frame)
        batch_indices.append(frame_idx)

        if len(batch_frames) >= args.batch:
            run_batch(batch_frames, batch_indices)
            batch_frames.clear()
            batch_indices.clear()

        frame_idx += 1
        if total > 0 and frame_idx % 50 == 0:
            print(f"Processed {frame_idx}/{total}")
        elif total < 0 and frame_idx % 50 == 0:
            print(f"Processed {frame_idx} frames")

    # flush remaining
    run_batch(batch_frames, batch_indices)

    cap.release()
    if writer is not None:
        writer.release()

    print("Done.")
    if args.save_video:
        print(f"Saved video: {save_dir / Path(args.video).name}")
    if args.save_txt:
        print(f"Saved labels: {labels_dir}")


if __name__ == "__main__":
    main()