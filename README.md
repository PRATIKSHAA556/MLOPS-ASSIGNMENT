# MLOps Batch Job — Task 0

A minimal MLOps-style batch pipeline that loads OHLCV data, computes a rolling mean on the `close` price, generates binary trading signals, and outputs structured metrics.

---

## Project Structure

```
mlops-task/
├── run.py           # Main pipeline script
├── config.yaml      # Configuration (seed, window, version)
├── data.csv         # 10,000-row OHLCV dataset
├── requirements.txt # Python dependencies
├── Dockerfile       # Docker packaging
├── metrics.json     # Sample output from a successful run
├── run.log          # Sample log from a successful run
└── README.md        # This file
```

---

## Local Run

### Prerequisites
- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the pipeline

```bash
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

---

## Docker Build & Run

### Build

```bash
docker build -t mlops-task .
```

### Run

```bash
docker run --rm mlops-task
```

The container includes `data.csv` and `config.yaml`, runs the pipeline, writes `metrics.json` and `run.log` internally, and prints the final metrics JSON to stdout.

- Exit code `0` = success
- Exit code `1` = failure (error metrics still written)

---

## Configuration (`config.yaml`)

| Field     | Description                              |
|-----------|------------------------------------------|
| `seed`    | Random seed for reproducibility          |
| `window`  | Rolling mean window size                 |
| `version` | Pipeline version label in output metrics |

---

## Signal Logic

- Compute a rolling mean on `close` using the configured `window`
- The first `window - 1` rows produce NaN rolling means and are **excluded** from signal computation
- For each valid row: `signal = 1` if `close > rolling_mean`, else `signal = 0`
- `signal_rate = mean(signal)` over valid rows only

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.5093,
  "latency_ms": 114,
  "seed": 42,
  "status": "success"
}
```

On error, the output looks like:

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found in CSV."
}
```

---

## Validation & Error Handling

The pipeline handles:
- Missing input file or config file
- Invalid YAML in config
- Missing required config fields (`seed`, `window`, `version`)
- Empty CSV file
- Invalid CSV format
- Missing `close` column
- Non-numeric values in `close` column
