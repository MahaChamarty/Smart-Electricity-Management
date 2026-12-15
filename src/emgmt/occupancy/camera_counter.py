"""Local privacy-preserving YOLO person-counter publishing only integer zone counts over MQTT."""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from emgmt.config import OccupancyConfig, load_app_config
from emgmt.occupancy.resolver import is_sensitive_zone
from emgmt.stream.protocol import DEFAULT_TOPIC_PREFIX, make_envelope, publish_json

PERSON_CLASS_ID = 0  # COCO person class only; zero face recognition


def topic_occupancy(zone: str, prefix: str = DEFAULT_TOPIC_PREFIX) -> str:
    return f"{prefix}/occupancy/{zone}"


def generate_synthetic_silhouette_frame(
    n_people: int,
    width: int = 320,
    height: int = 240,
    frame_idx: int = 0,
) -> np.ndarray:
    """Create a privacy-safe in-memory silhouette frame (zero real faces) for demo testing."""
    frame = np.full((height, width, 3), 235, dtype=np.uint8)
    for i in range(max(0, int(n_people))):
        cx = 60 + i * 70 + int(6 * np.sin(0.2 * frame_idx + i))
        cy = 125
        # Blurred anonymous silhouette (head + torso oval)
        cv2.circle(frame, (cx, cy - 35), 14, (55, 65, 80), -1)
        cv2.ellipse(frame, (cx, cy + 12), (20, 36), 0, 0, 360, (55, 65, 80), -1)
    return frame


def count_silhouettes_fallback(
    frame: np.ndarray,
) -> tuple[list[tuple[int, int, int, int, float]], int]:
    """Offline fallback detector for synthetic silhouette demo frames when YOLO lacks weights."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mask = (gray < 150).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int, float]] = []
    for cnt in contours:
        if cv2.contourArea(cnt) >= 400:
            x, y, w, h = cv2.boundingRect(cnt)
            boxes.append((x, y, x + w, y + h, 0.92))
    return boxes, len(boxes)


class CameraZoneCounter:
    """Processes video/webcam locally via YOLO (person class only), discards frames immediately."""

    def __init__(
        self,
        zone: str,
        occupancy_cfg: OccupancyConfig,
        model_path: str | Path = "yolov8n.pt",
        blur_boxes: bool = True,
        allow_demo_silhouette: bool = False,
    ) -> None:
        if is_sensitive_zone(zone, occupancy_cfg.sensitive_zone_keywords):
            raise ValueError(f"Refusing camera counter on sensitive zone '{zone}'")
        if str(zone) not in set(occupancy_cfg.opted_in_camera_zones):
            raise ValueError(
                f"Zone '{zone}' is not opted in under config/settings.yaml "
                "occupancy.opted_in_camera_zones"
            )
        self.zone = str(zone)
        self.cfg = occupancy_cfg
        self.model_path = str(model_path)
        self.blur_boxes = bool(blur_boxes)
        self.allow_demo_silhouette = bool(allow_demo_silhouette)
        self._window: deque[int] = deque(maxlen=max(1, int(occupancy_cfg.camera_smoothing_frames)))
        self._model: Any = None
        self._seq: int = 0

    def _load_yolo_if_available(self) -> Any:
        if self._model is not None:
            return self._model
        p = Path(self.model_path)
        if p.exists():
            from ultralytics import YOLO

            self._model = YOLO(str(p))
            return self._model
        if not self.allow_demo_silhouette:
            from ultralytics import YOLO

            self._model = YOLO(self.model_path)
            return self._model
        return None

    def process_frame(
        self,
        frame: np.ndarray,
        preview: bool = False,
    ) -> tuple[int, float, int]:
        """Count persons in one frame, optionally show blurred preview, and discard frame.

        Returns `(smoothed_count, mean_confidence, raw_count)`.
        """
        yolo = self._load_yolo_if_available()
        boxes: list[tuple[int, int, int, int, float]] = []

        if yolo is not None:
            # Run Ultralytics YOLO restricted strictly to COCO person class [0]
            results = yolo.predict(
                source=frame,
                classes=[PERSON_CLASS_ID],
                conf=self.cfg.camera_confidence_threshold,
                verbose=False,
            )
            if results:
                r0 = results[0]
                if getattr(r0, "boxes", None) is not None and len(r0.boxes) > 0:
                    xyxy = r0.boxes.xyxy.cpu().numpy()
                    confs = r0.boxes.conf.cpu().numpy()
                    for coords, cf in zip(xyxy, confs):
                        if float(cf) >= self.cfg.camera_confidence_threshold:
                            x1, y1, x2, y2 = (int(v) for v in coords)
                            boxes.append((x1, y1, x2, y2, float(cf)))
        else:
            # Offline synthetic silhouette fallback (never used for real webcam/video feeds)
            boxes, _ = count_silhouettes_fallback(frame)

        raw_count = len(boxes)
        mean_conf = float(np.mean([b[4] for b in boxes])) if boxes else 1.0
        self._window.append(raw_count)
        smoothed_count = int(round(float(np.median(list(self._window)))))

        if preview:
            disp = frame.copy()
            h_img, w_img = disp.shape[:2]
            for x1, y1, x2, y2, cf in boxes:
                cx1, cy1 = max(0, x1), max(0, y1)
                cx2, cy2 = min(w_img, x2), min(h_img, y2)
                if self.blur_boxes and cx2 > cx1 and cy2 > cy1:
                    roi = disp[cy1:cy2, cx1:cx2]
                    disp[cy1:cy2, cx1:cx2] = cv2.GaussianBlur(roi, (23, 23), 0)
                cv2.rectangle(disp, (cx1, cy1), (cx2, cy2), (0, 180, 90), 2)
                cv2.putText(
                    disp,
                    f"person {cf:.2f}",
                    (cx1, max(15, cy1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 180, 90),
                    1,
                )
            cv2.imshow(f"Privacy-Safe Zone Counter ({self.zone}) [No Recording]", disp)
            cv2.waitKey(1)
            del disp

        # Discard raw camera frame immediately; never write images or video to disk
        del frame
        return smoothed_count, mean_conf, raw_count

    def build_occupancy_message(
        self,
        scenario_id: str,
        sim_ts: pd.Timestamp | str,
        count: int,
        confidence: float,
        is_demo_only: bool = True,
    ) -> dict[str, Any]:
        """Construct single-number MQTT message for an opted-in zone."""
        self._seq += 1
        return make_envelope(
            scenario_id=scenario_id,
            load_id=f"occ_{self.zone}",
            sim_timestamp=sim_ts,
            seq=self._seq,
            zone=self.zone,
            source="camera",
            count=int(count),
            confidence=round(float(confidence), 3),
            is_demo_only=bool(is_demo_only),
            privacy_note="Frames discarded immediately; single aggregate zone count only.",
        )

    def run_stream(
        self,
        source: int | str,
        scenario_id: str,
        mqtt_host: str = "localhost",
        mqtt_port: int = 1883,
        interval_sec: float = 1.0,
        max_intervals: int | None = 10,
        preview: bool = False,
        publish_mqtt: bool = True,
    ) -> list[dict[str, Any]]:
        """Read webcam/video/demo-silhouette frames, smooth count, and publish 1 number/interval."""
        import paho.mqtt.client as mqtt

        client: mqtt.Client | None = None
        if publish_mqtt:
            client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2)
            client.connect(mqtt_host, mqtt_port, keepalive=60)
            client.loop_start()

        cap = None if source == "demo-silhouette" else cv2.VideoCapture(source)
        emitted: list[dict[str, Any]] = []
        try:
            idx = 0
            while max_intervals is None or idx < max_intervals:
                if source == "demo-silhouette":
                    # Scripted demo-only silhouette pattern: empty -> 2 people -> empty
                    n_demo = 2 if 2 <= idx < 6 else 0
                    frame = generate_synthetic_silhouette_frame(n_demo, frame_idx=idx)
                else:
                    assert cap is not None
                    ok, frame = cap.read()
                    if not ok:
                        break
                count, conf, _ = self.process_frame(frame, preview=preview)
                now_ts = pd.Timestamp.now(tz="Asia/Bangkok")
                msg = self.build_occupancy_message(
                    scenario_id=scenario_id,
                    sim_ts=now_ts,
                    count=count,
                    confidence=conf,
                    is_demo_only=True,
                )
                if client is not None:
                    publish_json(client, topic_occupancy(self.zone), msg, wait_for_pub=True)
                emitted.append(msg)
                idx += 1
                if interval_sec > 0:
                    time.sleep(interval_sec)
        finally:
            if cap is not None:
                cap.release()
            if preview:
                cv2.destroyAllWindows()
            if client is not None:
                client.loop_stop()
                client.disconnect()
        return emitted


def main() -> int:
    parser = argparse.ArgumentParser(description="Local privacy-safe YOLO zone people counter")
    parser.add_argument("--zone", default="Floor6_z1", help="Opted-in zone name")
    parser.add_argument(
        "--source",
        default="demo-silhouette",
        help="Webcam index (e.g. 0), video path, or 'demo-silhouette'",
    )
    parser.add_argument("--scenario-id", default="demo_live")
    parser.add_argument("--interval-sec", type=float, default=1.0)
    parser.add_argument("--max-intervals", type=int, default=8)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--blur", action="store_true", default=True)
    parser.add_argument("--no-mqtt", action="store_true")
    args = parser.parse_args()

    cfg = load_app_config(Path("config"))
    src: int | str = int(args.source) if args.source.isdigit() else args.source
    counter = CameraZoneCounter(
        zone=args.zone,
        occupancy_cfg=cfg.settings.occupancy,
        blur_boxes=args.blur,
        allow_demo_silhouette=(src == "demo-silhouette"),
    )
    msgs = counter.run_stream(
        source=src,
        scenario_id=args.scenario_id,
        mqtt_host=cfg.settings.mqtt.host,
        mqtt_port=cfg.settings.mqtt.port,
        interval_sec=args.interval_sec,
        max_intervals=args.max_intervals,
        preview=args.preview,
        publish_mqtt=not args.no_mqtt,
    )
    print(f"Published {len(msgs)} occupancy count messages for zone={args.zone} (no frames saved).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
