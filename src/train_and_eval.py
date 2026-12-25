from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    data_yaml = str(Path("configs/data.yaml").resolve())
    model = YOLO("yolo11n.pt")
    model.train(
        data=data_yaml,
        epochs=20,
        imgsz=640,
        batch=16,
        seed=42,
        project="runs",
        name="yolo11n_crowdhuman_5k",
        workers=2,
    )
    metrics = model.val(
        data=data_yaml,
        split="test",
        project="runs",
        name="yolo11n_crowdhuman_5k_test",
    )
    print(
        f"Test Precision={metrics.box.mp:.4f}, "
        f"Recall={metrics.box.mr:.4f}, "
        f"mAP50={metrics.box.map50:.4f}, "
        f"mAP50-95={metrics.box.map:.4f}"
    )


if __name__ == "__main__":
    main()
