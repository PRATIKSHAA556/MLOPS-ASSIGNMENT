import argparse
import csv
import json
import logging
import time
import sys
import yaml
import numpy as np


def setup_logging(log_file):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ],
    )


def load_config(config_path):
    logging.info(f"Loading config from: {config_path}")
    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Config file not found: {config_path}")
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML in config: {e}")

    required_fields = ["seed", "window", "version"]
    for field in required_fields:
        if field not in config:
            raise ValueError(f"Missing required config field: '{field}'")

    logging.info(
        f"Config loaded — seed={config['seed']}, window={config['window']}, version={config['version']}"
    )
    return config


def load_dataset(input_path):
    logging.info(f"Loading dataset from: {input_path}")
    try:
        with open(input_path, "r") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
    except FileNotFoundError:
        raise FileNotFoundError(f"Input file not found: {input_path}")
    except csv.Error as e:
        raise ValueError(f"Invalid CSV format: {e}")

    if not rows:
        raise ValueError("Input CSV is empty.")

    if "close" not in rows[0]:
        raise KeyError("Required column 'close' not found in CSV.")

    try:
        close_prices = [float(row["close"]) for row in rows]
    except ValueError as e:
        raise ValueError(f"Non-numeric value in 'close' column: {e}")

    logging.info(f"Loaded {len(close_prices)} rows from dataset.")
    return close_prices


def compute_rolling_mean(close_prices, window):
    logging.info(f"Computing rolling mean with window={window}.")
    prices = np.array(close_prices)
    rolling_mean = np.full(len(prices), np.nan)

    for i in range(window - 1, len(prices)):
        rolling_mean[i] = np.mean(prices[i - window + 1 : i + 1])

    logging.info("Rolling mean computation complete.")
    return rolling_mean


def compute_signal(close_prices, rolling_mean):
    logging.info("Generating binary signals.")
    prices = np.array(close_prices)
    # Only generate signals where rolling_mean is not NaN (i.e., from index window-1 onwards)
    valid = ~np.isnan(rolling_mean)
    signal = np.zeros(len(prices), dtype=int)
    signal[valid] = (prices[valid] > rolling_mean[valid]).astype(int)
    logging.info("Signal generation complete.")
    return signal, valid


def write_metrics(output_path, data):
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    logging.info(f"Metrics written to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="MLOps batch job")
    parser.add_argument("--input", required=True, help="Path to input CSV")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    parser.add_argument("--output", required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, help="Path to log file")
    args = parser.parse_args()

    setup_logging(args.log_file)
    logging.info("=== Job started ===")
    start_time = time.time()

    version = "unknown"

    try:
        # Load and validate config
        config = load_config(args.config)
        version = config["version"]
        seed = config["seed"]
        window = config["window"]

        # Set seed for reproducibility
        np.random.seed(seed)
        logging.info(f"Random seed set to {seed}")

        # Load and validate dataset
        close_prices = load_dataset(args.input)

        # Compute rolling mean
        rolling_mean = compute_rolling_mean(close_prices, window)

        # Generate signals
        signal, valid_mask = compute_signal(close_prices, rolling_mean)

        # Compute metrics (only on valid rows)
        rows_processed = int(valid_mask.sum())
        signal_rate = float(np.mean(signal[valid_mask]))
        latency_ms = int((time.time() - start_time) * 1000)

        logging.info(
            f"Metrics — rows_processed={rows_processed}, signal_rate={signal_rate:.4f}, latency_ms={latency_ms}"
        )

        metrics = {
            "version": version,
            "rows_processed": rows_processed,
            "metric": "signal_rate",
            "value": round(signal_rate, 4),
            "latency_ms": latency_ms,
            "seed": seed,
            "status": "success",
        }

        write_metrics(args.output, metrics)
        logging.info("=== Job completed successfully ===")
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as e:
        logging.error(f"Job failed: {e}")
        error_metrics = {
            "version": version,
            "status": "error",
            "error_message": str(e),
        }
        try:
            write_metrics(args.output, error_metrics)
        except Exception as write_err:
            logging.error(f"Could not write error metrics: {write_err}")
        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
