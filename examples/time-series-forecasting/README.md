# Time Series Forecasting

The example shows you how to:

- Turn a univariate time series into supervised learning samples with a
  sliding window: the past 24 values are the input, the next value is the
  target.
- Split the windows chronologically, so validation samples are always more
  recent than training samples (no leakage from the future).
- Train a small MLP forecaster with Burn's `Learner` and compare its
  validation loss against a naive baseline ("next value = last observed
  value").

The series is synthetic (trend + daily/weekly seasonality + deterministic
noise), so the example needs no dataset download and produces the same data
on every run. To forecast your own series, replace `synthetic_series` in
`src/data.rs` with your values.

The example can be run like so:

```bash
git clone https://github.com/tracel-ai/burn.git
cd burn
# Use the --release flag to really speed up training.
echo "Using flex backend"
cargo run -p time-series-forecasting --example forecast --release --features flex
echo "Using wgpu backend"
cargo run -p time-series-forecasting --example forecast --release --features wgpu
```
