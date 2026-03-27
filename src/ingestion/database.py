"""
src/ingestion/database.py
─────────────────────────
Local database layer for development (SQLite).
Production equivalent: TimescaleDB hypertable on PostgreSQL 16.

Schema mirrors the production TimescaleDB design exactly —
swapping the connection string is all that's needed for cloud deploy.

Tables:
    equipment         — equipment metadata registry
    sensor_readings   — raw time-series sensor data (hypertable in prod)
    anomaly_events    — detected anomalies with severity + scores
    rul_predictions   — RUL forecasts with confidence intervals
    maintenance_jobs  — optimised maintenance schedule output

Usage:
    from src.ingestion.database import Database
    db = Database()
    db.setup()
    db.insert_sensor_batch(df, dataset='FD001', split='train')
    print(db.stats())
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import pandas as pd


DB_PATH = Path("data/predictive_maintenance.db")

TIMESCALE_DSN = (
    "postgresql://pm_user:pm_password@localhost:5432/predictive_maintenance"
)


class Database:
    """
    Thin wrapper around SQLite for local dev.
    All method signatures match the production TimescaleDB client.
    """

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ── Schema ────────────────────────────────────────────────────────────────

    def setup(self):
        """Create all tables and indexes."""
        print(f"[DB] Setting up database at {self.db_path}")
        with self._conn() as conn:
            self._create_equipment_table(conn)
            self._create_sensor_readings_table(conn)
            self._create_anomaly_events_table(conn)
            self._create_rul_predictions_table(conn)
            self._create_maintenance_jobs_table(conn)
            self._create_indexes(conn)
        print("[DB] Schema ready.")

    def _create_equipment_table(self, conn):
        """
        Production TimescaleDB equivalent:
            CREATE TABLE equipment (
                equipment_id    VARCHAR(64) PRIMARY KEY,
                unit_id         INTEGER NOT NULL,
                dataset         VARCHAR(16) NOT NULL,
                asset_type      VARCHAR(64) DEFAULT 'turbofan_engine',
                location        VARCHAR(128),
                commissioned_at TIMESTAMPTZ DEFAULT NOW(),
                metadata        JSONB
            );
        """
        conn.execute("""
            CREATE TABLE IF NOT EXISTS equipment (
                equipment_id    TEXT PRIMARY KEY,
                unit_id         INTEGER NOT NULL,
                dataset         TEXT NOT NULL,
                asset_type      TEXT DEFAULT 'turbofan_engine',
                location        TEXT DEFAULT 'Test facility',
                commissioned_at TEXT DEFAULT (datetime('now')),
                metadata        TEXT
            )
        """)

    def _create_sensor_readings_table(self, conn):
        """
        Core time-series table — the hypertable in production.

        Production TimescaleDB equivalent:
            CREATE TABLE sensor_readings (
                time         TIMESTAMPTZ NOT NULL,
                equipment_id VARCHAR(64) REFERENCES equipment,
                cycle        INTEGER NOT NULL,
                op_setting_1 FLOAT, op_setting_2 FLOAT, op_setting_3 FLOAT,
                s_1..s_21    FLOAT,
                dataset      VARCHAR(16),
                split        VARCHAR(8)
            );
            SELECT create_hypertable('sensor_readings', 'time',
                chunk_time_interval => INTERVAL '7 days');
            ALTER TABLE sensor_readings
                SET (timescaledb.compress,
                     timescaledb.compress_segmentby = 'equipment_id');
            SELECT add_compression_policy('sensor_readings', INTERVAL '1 month');
        """
        sensor_cols = " ".join([f"s_{i} REAL," for i in range(1, 22)])
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS sensor_readings (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                time         TEXT NOT NULL,
                equipment_id TEXT NOT NULL,
                cycle        INTEGER NOT NULL,
                op_setting_1 REAL, op_setting_2 REAL, op_setting_3 REAL,
                {sensor_cols}
                dataset      TEXT,
                split        TEXT,
                FOREIGN KEY (equipment_id) REFERENCES equipment(equipment_id)
            )
        """)

    def _create_anomaly_events_table(self, conn):
        conn.execute("""
            CREATE TABLE IF NOT EXISTS anomaly_events (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                time            TEXT NOT NULL,
                equipment_id    TEXT NOT NULL,
                cycle           INTEGER NOT NULL,
                anomaly_score   REAL NOT NULL,
                threshold       REAL NOT NULL,
                severity        TEXT CHECK (severity IN
                                    ('low','medium','high','critical')),
                model_name      TEXT,
                features_json   TEXT,
                acknowledged    INTEGER DEFAULT 0,
                acknowledged_by TEXT,
                acknowledged_at TEXT,
                FOREIGN KEY (equipment_id) REFERENCES equipment(equipment_id)
            )
        """)

    def _create_rul_predictions_table(self, conn):
        conn.execute("""
            CREATE TABLE IF NOT EXISTS rul_predictions (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                time          TEXT NOT NULL,
                equipment_id  TEXT NOT NULL,
                cycle         INTEGER NOT NULL,
                rul_predicted REAL NOT NULL,
                rul_lower_90  REAL,
                rul_upper_90  REAL,
                rul_actual    REAL,
                model_name    TEXT,
                model_version TEXT,
                mape          REAL,
                horizon       INTEGER DEFAULT 1,
                FOREIGN KEY (equipment_id) REFERENCES equipment(equipment_id)
            )
        """)

    def _create_maintenance_jobs_table(self, conn):
        conn.execute("""
            CREATE TABLE IF NOT EXISTS maintenance_jobs (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at     TEXT DEFAULT (datetime('now')),
                equipment_id   TEXT NOT NULL,
                scheduled_date TEXT NOT NULL,
                job_type       TEXT NOT NULL,
                estimated_cost REAL,
                downtime_hours REAL,
                technician_id  TEXT,
                parts_required TEXT,
                priority       TEXT CHECK (priority IN
                                    ('low','medium','high','critical')),
                status         TEXT DEFAULT 'scheduled',
                notes          TEXT,
                FOREIGN KEY (equipment_id) REFERENCES equipment(equipment_id)
            )
        """)

    def _create_indexes(self, conn):
        indexes = [
            "CREATE INDEX IF NOT EXISTS idx_sr_equip_time  ON sensor_readings(equipment_id, time)",
            "CREATE INDEX IF NOT EXISTS idx_sr_cycle       ON sensor_readings(cycle)",
            "CREATE INDEX IF NOT EXISTS idx_ae_equip_time  ON anomaly_events(equipment_id, time)",
            "CREATE INDEX IF NOT EXISTS idx_ae_severity    ON anomaly_events(severity)",
            "CREATE INDEX IF NOT EXISTS idx_rul_equip_time ON rul_predictions(equipment_id, time)",
            "CREATE INDEX IF NOT EXISTS idx_mj_equip_date  ON maintenance_jobs(equipment_id, scheduled_date)",
        ]
        for idx in indexes:
            conn.execute(idx)
        print(f"[DB] Created {len(indexes)} indexes.")

    # ── Equipment ─────────────────────────────────────────────────────────────

    def register_equipment(self, unit_id: int, dataset: str) -> str:
        equipment_id = f"{dataset}_unit_{unit_id:03d}"
        with self._conn() as conn:
            conn.execute("""
                INSERT OR IGNORE INTO equipment (equipment_id, unit_id, dataset)
                VALUES (?, ?, ?)
            """, (equipment_id, unit_id, dataset))
        return equipment_id

    def register_all_equipment(self, df: pd.DataFrame, dataset: str):
        for uid in df["unit_id"].unique():
            self.register_equipment(int(uid), dataset)
        print(f"[DB] Registered {df['unit_id'].nunique()} engines for {dataset}.")

    # ── Sensor ingestion ──────────────────────────────────────────────────────

    def insert_sensor_batch(self, df: pd.DataFrame, dataset: str, split: str):
        """Bulk-insert a DataFrame of sensor readings."""
        sensor_cols = [f"s_{i}" for i in range(1, 22)]
        col_names = (
            "time, equipment_id, cycle, "
            "op_setting_1, op_setting_2, op_setting_3, "
            + ", ".join([f"s_{i}" for i in range(1, 22)])
            + ", dataset, split"
        )
        placeholders = ", ".join(["?"] * (3 + 3 + 21 + 2))

        records = []
        for _, row in df.iterrows():
            equipment_id = f"{dataset}_unit_{int(row['unit_id']):03d}"
            cycle = int(row["cycle"])
            # Simulate a timestamp from cycle number
            hours, mins = divmod(cycle, 60)
            ts = f"2024-01-{(hours // 24) + 1:02d}T{hours % 24:02d}:{mins:02d}:00"
            record = (
                ts,
                equipment_id,
                cycle,
                float(row.get("setting_1", 0)),
                float(row.get("setting_2", 0)),
                float(row.get("setting_3", 0)),
                *[float(row.get(s, 0)) for s in sensor_cols],
                dataset,
                split,
            )
            records.append(record)

        with self._conn() as conn:
            conn.executemany(
                f"INSERT INTO sensor_readings ({col_names}) VALUES ({placeholders})",
                records,
            )
        print(f"[DB] Inserted {len(records):,} rows → {dataset}/{split}.")

    # ── Query helpers ─────────────────────────────────────────────────────────

    def get_sensor_readings(self, equipment_id: str, limit: int = 1000) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql_query(
                "SELECT * FROM sensor_readings WHERE equipment_id = ? ORDER BY cycle LIMIT ?",
                conn, params=(equipment_id, limit),
            )

    def get_latest_rul(self, equipment_id: str) -> Optional[dict]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM rul_predictions WHERE equipment_id = ? ORDER BY cycle DESC LIMIT 1",
                (equipment_id,),
            ).fetchone()
        return dict(row) if row else None

    def stats(self) -> dict:
        """Return row counts for all tables."""
        tables = ["equipment", "sensor_readings",
                  "anomaly_events", "rul_predictions", "maintenance_jobs"]
        with self._conn() as conn:
            return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                    for t in tables}
