
-- Production TimescaleDB Schema

CREATE TABLE equipment (
    equipment_id    VARCHAR(64) PRIMARY KEY,
    unit_id         INTEGER NOT NULL,
    dataset         VARCHAR(16) NOT NULL,
    asset_type      VARCHAR(64) DEFAULT 'turbofan_engine',
    location        VARCHAR(128),
    commissioned_at TIMESTAMPTZ DEFAULT NOW(),
    metadata        JSONB
);

CREATE TABLE sensor_readings (
    time         TIMESTAMPTZ NOT NULL,
    equipment_id VARCHAR(64) NOT NULL REFERENCES equipment,
    cycle        INTEGER NOT NULL,
    op_setting_1 FLOAT, op_setting_2 FLOAT, op_setting_3 FLOAT,
    s_1 FLOAT,  s_2 FLOAT,  s_3 FLOAT,  s_4 FLOAT,  s_5 FLOAT,
    s_6 FLOAT,  s_7 FLOAT,  s_8 FLOAT,  s_9 FLOAT,  s_10 FLOAT,
    s_11 FLOAT, s_12 FLOAT, s_13 FLOAT, s_14 FLOAT, s_15 FLOAT,
    s_16 FLOAT, s_17 FLOAT, s_18 FLOAT, s_19 FLOAT, s_20 FLOAT,
    s_21 FLOAT,
    dataset VARCHAR(16),
    split   VARCHAR(8)
);

-- Hypertable: 7-day chunks
SELECT create_hypertable('sensor_readings', 'time',
    chunk_time_interval => INTERVAL '7 days');

-- Compression: chunks older than 1 month
ALTER TABLE sensor_readings
    SET (timescaledb.compress,
         timescaledb.compress_segmentby = 'equipment_id');
SELECT add_compression_policy('sensor_readings', INTERVAL '1 month');

-- Continuous aggregate: hourly stats
CREATE MATERIALIZED VIEW sensor_hourly
WITH (timescaledb.continuous) AS
SELECT time_bucket('1 hour', time) AS bucket,
       equipment_id,
       AVG(s_2) AS s2_mean, STDDEV(s_2) AS s2_std,
       AVG(s_7) AS s7_mean, STDDEV(s_7) AS s7_std,
       COUNT(*) AS n_readings
FROM sensor_readings
GROUP BY bucket, equipment_id WITH NO DATA;

CREATE TABLE anomaly_events (
    time          TIMESTAMPTZ NOT NULL,
    equipment_id  VARCHAR(64) REFERENCES equipment,
    cycle         INTEGER NOT NULL,
    anomaly_score FLOAT NOT NULL,
    threshold     FLOAT NOT NULL,
    severity      VARCHAR(16) CHECK (severity IN ('low','medium','high','critical')),
    model_name    VARCHAR(64),
    acknowledged  BOOLEAN DEFAULT FALSE
);
SELECT create_hypertable('anomaly_events', 'time',
    chunk_time_interval => INTERVAL '7 days');

CREATE TABLE rul_predictions (
    time          TIMESTAMPTZ NOT NULL,
    equipment_id  VARCHAR(64) REFERENCES equipment,
    cycle         INTEGER NOT NULL,
    rul_predicted FLOAT NOT NULL,
    rul_lower_90  FLOAT,
    rul_upper_90  FLOAT,
    rul_actual    FLOAT,
    model_name    VARCHAR(64),
    model_version VARCHAR(32),
    mape          FLOAT
);
SELECT create_hypertable('rul_predictions', 'time',
    chunk_time_interval => INTERVAL '7 days');
