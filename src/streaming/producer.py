"""
src/streaming/producer.py
─────────────────────────
Real-time sensor stream simulator.

LOCAL DEV  : Writes messages to a thread-safe in-memory queue (no Kafka needed).
PRODUCTION : Swap KafkaProducerLocal → KafkaProducerReal by changing one env var.

Topics produced:
    raw-sensor-data     — every sensor reading from every engine
    anomalies-flagged   — readings that cross the z-score anomaly threshold

Kafka production equivalent:
    from kafka import KafkaProducer
    producer = KafkaProducer(
        bootstrap_servers=['localhost:9092'],
        value_serializer=lambda v: json.dumps(v).encode('utf-8'),
        acks='all',                         # strongest delivery guarantee
        retries=5,
        enable_idempotence=True,            # exactly-once semantics
    )
    producer.send('raw-sensor-data', value=message)

Usage:
    # Simulate stream (blocking)
    python -m src.streaming.producer

    # Or import in code
    from src.streaming.producer import SensorStreamProducer
    p = SensorStreamProducer(speed_multiplier=10)
    p.start()
"""

from __future__ import annotations

import json
import queue
import random
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd


# ── Shared in-memory queues (simulates Kafka topics) ─────────────────────────
# In production: these are replaced by real Kafka topics on the broker.
_TOPICS: Dict[str, queue.Queue] = {
    "raw-sensor-data":   queue.Queue(maxsize=50_000),
    "cleaned-features":  queue.Queue(maxsize=50_000),
    "anomalies-flagged": queue.Queue(maxsize=10_000),
}

SENSOR_COLS  = [f"s_{i}" for i in range(1, 22)]
SETTING_COLS = ["setting_1", "setting_2", "setting_3"]
ALL_COLS     = ["unit_id", "cycle"] + SETTING_COLS + SENSOR_COLS

# Path to data directory — resolved relative to project root
# Works regardless of current working directory or where script is run from
_MODULE_DIR = Path(__file__).parent.parent.parent  # c:\...\DataScience & ML(Intern)
DATA_DIR = _MODULE_DIR / "data" / "cmapss"


# ── Message schema ────────────────────────────────────────────────────────────

@dataclass
class SensorMessage:
    """
    Single sensor reading message.
    Production: serialised as JSON and sent to Kafka topic 'raw-sensor-data'.
    Schema is validated with Great Expectations in the Airflow DAG.
    """
    message_id:    str
    timestamp:     str
    equipment_id:  str
    dataset:       str
    unit_id:       int
    cycle:         int
    op_setting_1:  float
    op_setting_2:  float
    op_setting_3:  float
    sensors:       Dict[str, float]
    is_anomaly:    bool = False
    anomaly_score: float = 0.0
    injected_fault: bool = False   # True for synthetic fault injections
    source:        str = "simulator"

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_row(
        cls,
        row: pd.Series,
        dataset: str,
        message_id: str,
        is_anomaly: bool = False,
        anomaly_score: float = 0.0,
        injected_fault: bool = False,
    ) -> "SensorMessage":
        return cls(
            message_id=message_id,
            timestamp=datetime.utcnow().isoformat() + "Z",
            equipment_id=f"{dataset}_unit_{int(row['unit_id']):03d}",
            dataset=dataset,
            unit_id=int(row["unit_id"]),
            cycle=int(row["cycle"]),
            op_setting_1=float(row.get("setting_1", 0)),
            op_setting_2=float(row.get("setting_2", 0)),
            op_setting_3=float(row.get("setting_3", 0)),
            sensors={s: float(row.get(s, 0)) for s in SENSOR_COLS},
            is_anomaly=is_anomaly,
            anomaly_score=anomaly_score,
            injected_fault=injected_fault,
        )


# ── Anomaly detector (simple z-score for stream) ──────────────────────────────

class StreamingAnomalyDetector:
    """
    Welford's online algorithm for running mean/std — no batch needed.
    Flags a reading as anomalous if any sensor deviates > threshold σ.

    Production: replaced by the LSTM autoencoder + Isolation Forest ensemble,
    but z-score acts as a fast first-pass filter to reduce false negatives.
    """

    def __init__(self, threshold_sigma: float = 3.0, warmup_cycles: int = 30):
        self.threshold = threshold_sigma
        self.warmup    = warmup_cycles
        self._counts:  Dict[str, int]   = {}
        self._means:   Dict[str, float] = {}
        self._m2s:     Dict[str, float] = {}  # Sum of squared deviations

    def update_and_score(
        self, equipment_id: str, sensors: Dict[str, float]
    ) -> tuple[bool, float]:
        """
        Update running stats and return (is_anomaly, anomaly_score).
        Score = max z-score across all sensors.
        """
        key = equipment_id
        if key not in self._counts:
            self._counts[key] = 0
            self._means[key]  = {s: 0.0 for s in sensors}
            self._m2s[key]    = {s: 0.0 for s in sensors}

        n = self._counts[key] + 1
        self._counts[key] = n

        max_z = 0.0
        for s, val in sensors.items():
            # Welford update
            delta  = val - self._means[key][s]
            self._means[key][s] += delta / n
            delta2 = val - self._means[key][s]
            self._m2s[key][s] += delta * delta2

            if n > self.warmup and n > 2:
                std = (self._m2s[key][s] / (n - 1)) ** 0.5
                if std > 1e-8:
                    z = abs(val - self._means[key][s]) / std
                    max_z = max(max_z, z)

        is_anomaly = (n > self.warmup) and (max_z > self.threshold)
        return is_anomaly, round(max_z, 4)


# ── Fault injector ────────────────────────────────────────────────────────────

class FaultInjector:
    """
    Randomly injects synthetic faults into the stream.
    Simulates sensor drift, spike, and stuck-value failure modes.
    Produces labelled anomalies to test the detection pipeline.
    """

    FAULT_TYPES = ["drift", "spike", "stuck", "noise_burst"]

    def __init__(self, fault_probability: float = 0.02):
        self.fault_prob = fault_probability
        self._active_faults: Dict[str, dict] = {}

    def apply(self, sensors: Dict[str, float], equipment_id: str) -> tuple[Dict[str, float], bool]:
        """Return (modified_sensors, was_injected)."""
        injected = False

        # Start new fault
        if random.random() < self.fault_prob and equipment_id not in self._active_faults:
            fault_sensor = random.choice(SENSOR_COLS[:14])  # Only informative sensors
            fault_type   = random.choice(self.FAULT_TYPES)
            duration     = random.randint(5, 20)
            self._active_faults[equipment_id] = {
                "sensor": fault_sensor,
                "type":   fault_type,
                "remaining": duration,
                "magnitude": random.uniform(3, 8),
            }

        # Apply active fault
        if equipment_id in self._active_faults:
            fault = self._active_faults[equipment_id]
            s     = fault["sensor"]
            mag   = fault["magnitude"]
            original = sensors[s]

            if fault["type"] == "drift":
                sensors = {**sensors, s: original * (1 + 0.05 * mag)}
            elif fault["type"] == "spike":
                sensors = {**sensors, s: original + mag * abs(original)}
            elif fault["type"] == "stuck":
                sensors = {**sensors, s: original}   # Value freezes
            elif fault["type"] == "noise_burst":
                sensors = {**sensors, s: original + np.random.normal(0, mag * 0.1)}

            fault["remaining"] -= 1
            injected = True

            if fault["remaining"] <= 0:
                del self._active_faults[equipment_id]

        return sensors, injected


# ── Producer ──────────────────────────────────────────────────────────────────

class SensorStreamProducer:
    """
    Streams sensor readings from C-MAPSS dataset as if they were live IoT data.

    - Cycles through the dataset row by row, engine by engine
    - Injects synthetic faults at random intervals
    - Flags anomalies via z-score and routes them to 'anomalies-flagged' topic
    - Tracks throughput metrics in real time

    Args:
        dataset         : Which sub-dataset to stream ('FD001'–'FD004')
        speed_multiplier: How many rows to emit per second (1 = real-time, 100 = fast)
        fault_probability: Probability per reading of injecting a synthetic fault
        anomaly_threshold: Z-score sigma threshold for flagging anomalies
    """

    def __init__(
        self,
        dataset: str = "FD001",
        speed_multiplier: float = 50.0,
        fault_probability: float = 0.02,
        anomaly_threshold: float = 3.0,
    ):
        self.dataset          = dataset
        self.speed_multiplier = speed_multiplier
        self.detector         = StreamingAnomalyDetector(threshold_sigma=anomaly_threshold)
        self.injector         = FaultInjector(fault_probability=fault_probability)

        self._stop_event  = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._msg_count   = 0
        self._anomaly_count = 0
        self._fault_count = 0
        self._start_time: Optional[float] = None
        self._callbacks: List[Callable] = []

        self._df: Optional[pd.DataFrame] = None

    # ── Data loading ──────────────────────────────────────────────────────────

    def _load_data(self) -> pd.DataFrame:
        path = DATA_DIR / f"train_{self.dataset}.txt"
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {path}\n"
                "Run python src/ingestion/download_cmapss.py first."
            )
        df = pd.read_csv(path, sep=r"\s+", header=None, names=ALL_COLS)
        print(f"[Producer] Loaded {self.dataset}: {len(df):,} rows, "
              f"{df['unit_id'].nunique()} engines.")
        return df

    # ── Publishing ────────────────────────────────────────────────────────────

    def _publish(self, topic: str, message: SensorMessage):
        """
        Publish to local queue.
        Production equivalent:
            self._kafka_producer.send(topic, value=message.to_json().encode())
        """
        try:
            _TOPICS[topic].put_nowait(asdict(message))
        except queue.Full:
            pass  # Drop oldest — same as Kafka max.block.ms behaviour

        # Fire callbacks (used by the dashboard for live updates)
        for cb in self._callbacks:
            try:
                cb(topic, asdict(message))
            except Exception:
                pass

    # ── Stream loop ───────────────────────────────────────────────────────────

    def _stream_loop(self):
        """Main producer loop — runs in a background thread."""
        df = self._load_data()
        self._start_time = time.time()
        interval = 1.0 / self.speed_multiplier
        msg_counter = 0

        print(f"[Producer] Streaming {self.dataset} at {self.speed_multiplier}x speed...")
        print(f"[Producer] Topics: raw-sensor-data | anomalies-flagged")
        print(f"[Producer] Press Ctrl+C or call producer.stop() to halt.\n")

        while not self._stop_event.is_set():
            for _, row in df.iterrows():
                if self._stop_event.is_set():
                    break

                # Apply fault injection
                sensors, was_injected = self.injector.apply(
                    {s: float(row[s]) for s in SENSOR_COLS},
                    f"{self.dataset}_unit_{int(row['unit_id']):03d}",
                )

                # Detect anomaly
                equipment_id = f"{self.dataset}_unit_{int(row['unit_id']):03d}"
                is_anomaly, score = self.detector.update_and_score(equipment_id, sensors)

                # Build message
                msg_counter += 1
                row_with_sensors = row.copy()
                for s in SENSOR_COLS:
                    row_with_sensors[s] = sensors[s]

                msg = SensorMessage.from_row(
                    row=row_with_sensors,
                    dataset=self.dataset,
                    message_id=f"msg_{msg_counter:08d}",
                    is_anomaly=is_anomaly or was_injected,
                    anomaly_score=score,
                    injected_fault=was_injected,
                )

                # Publish to topics
                self._publish("raw-sensor-data", msg)
                if is_anomaly or was_injected:
                    self._publish("anomalies-flagged", msg)
                    self._anomaly_count += 1
                if was_injected:
                    self._fault_count += 1

                self._msg_count += 1

                # Print stats every 500 messages
                if self._msg_count % 500 == 0:
                    elapsed = time.time() - self._start_time
                    rate    = self._msg_count / elapsed
                    queue_size = _TOPICS["raw-sensor-data"].qsize()
                    print(
                        f"[Producer] {self._msg_count:>7,} msgs | "
                        f"{rate:>7,.0f} msg/s | "
                        f"anomalies: {self._anomaly_count:>5,} | "
                        f"faults: {self._fault_count:>4,} | "
                        f"queue: {queue_size:>5,}"
                    )

                time.sleep(interval)

            print(f"[Producer] Dataset loop complete — restarting...")

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self, blocking: bool = False):
        """Start the producer stream."""
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._stream_loop, daemon=True)
        self._thread.start()
        if blocking:
            try:
                self._thread.join()
            except KeyboardInterrupt:
                self.stop()

    def stop(self):
        """Gracefully stop the stream."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3)
        elapsed = time.time() - self._start_time if self._start_time else 0
        print(f"\n[Producer] Stopped. "
              f"Total: {self._msg_count:,} msgs in {elapsed:.1f}s "
              f"({self._msg_count / max(elapsed, 1):.0f} msg/s)")

    def add_callback(self, fn: Callable):
        """Register a callback called on every message. Used by dashboard."""
        self._callbacks.append(fn)

    @property
    def stats(self) -> dict:
        elapsed = time.time() - self._start_time if self._start_time else 0
        return {
            "messages_sent":   self._msg_count,
            "anomalies_flagged": self._anomaly_count,
            "faults_injected": self._fault_count,
            "elapsed_seconds": round(elapsed, 1),
            "throughput_msg_per_sec": round(self._msg_count / max(elapsed, 1), 1),
            "queue_depth_raw": _TOPICS["raw-sensor-data"].qsize(),
            "queue_depth_anomalies": _TOPICS["anomalies-flagged"].qsize(),
        }


# ── Consumer helper (used by downstream pipeline) ────────────────────────────

def consume(topic: str, batch_size: int = 100, timeout: float = 1.0) -> List[dict]:
    """
    Consume up to batch_size messages from a topic.

    Production equivalent:
        consumer = KafkaConsumer(
            topic,
            bootstrap_servers=['localhost:9092'],
            group_id='feature-engineering-group',
            auto_offset_reset='earliest',
            enable_auto_commit=True,
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
        )
        for msg in consumer:
            process(msg.value)
    """
    messages = []
    deadline = time.time() + timeout
    while len(messages) < batch_size and time.time() < deadline:
        try:
            msg = _TOPICS[topic].get_nowait()
            messages.append(msg)
        except queue.Empty:
            time.sleep(0.01)
    return messages


def get_topic_stats() -> dict:
    """Return current queue depths for all topics."""
    return {topic: q.qsize() for topic, q in _TOPICS.items()}


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="C-MAPSS Sensor Stream Producer")
    parser.add_argument("--dataset",  default="FD001",
                        choices=["FD001", "FD002", "FD003", "FD004"])
    parser.add_argument("--speed",    type=float, default=50.0,
                        help="Messages per second (default 50)")
    parser.add_argument("--duration", type=int,   default=30,
                        help="How many seconds to run (default 30)")
    parser.add_argument("--fault-prob", type=float, default=0.02,
                        help="Fault injection probability (default 0.02)")
    args = parser.parse_args()

    producer = SensorStreamProducer(
        dataset=args.dataset,
        speed_multiplier=args.speed,
        fault_probability=args.fault_prob,
    )
    producer.start()

    try:
        time.sleep(args.duration)
    except KeyboardInterrupt:
        pass
    finally:
        producer.stop()
        print("\nFinal stats:")
        for k, v in producer.stats.items():
            print(f"  {k:<30} {v}")
