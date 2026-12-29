# Weather forecast comparison across training seeds

The data is synthetic. The spread covers only LSTM training randomness. Every run uses the same series and test hours.

The LSTM had lower mean absolute error than all three baselines on every seed. Its average error was 1.017 °C. The best baseline, using the temperature from the same hour yesterday, averaged 1.130 °C. These results tell us how the models performed on this synthetic series only.

## Reproduce the comparison

Commit `d002238db0265c0e3147279b01e7b890dac49565`

Python 3.12.3, PyTorch 2.2.1+cpu, NumPy 1.26.4, Matplotlib 3.8.3, statsmodels 0.14.1, SciPy 1.17.1 and pandas 3.0.6.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python compare_seeds.py
```

Both default runs printed the same report. The output below excludes a Matplotlib cache warning on standard error.

```text
Data: SYNTHETIC hourly temperature (data_loader.generate_synthetic_weather), not real weather.
Test MAE in °C over the same 108 test hours for every model. 15 epochs per seed.
The epoch kept for each seed has the lowest validation loss. The test split chooses nothing.

Baseline MAE (no training seed, one value each)
  persistence            1.709
  seasonal_naive_24h     1.130
  sarima_100_100_24      1.142

LSTM MAE per seed, then LSTM minus each baseline (negative means the LSTM had lower error)
  seed      lstm          persistence   seasonal_naive_24h    sarima_100_100_24
     0     1.023               -0.686               -0.107               -0.119
     1     1.013               -0.696               -0.117               -0.129
     2     1.044               -0.665               -0.086               -0.098
     3     1.014               -0.695               -0.115               -0.128
     4     0.993               -0.716               -0.136               -0.149
  mean     1.017               -0.692               -0.112               -0.125
   std     0.018                0.018                0.018                0.018

LSTM had lower error than persistence on 5 of 5 seeds.
LSTM had lower error than seasonal_naive_24h on 5 of 5 seeds.
LSTM had lower error than sarima_100_100_24 on 5 of 5 seeds.

std is the sample standard deviation over seeds (n - 1). The baselines do not change with the seed,
so the spread is the same in every column and comes only from LSTM training.
Varying the training seed does not measure uncertainty about the data: every run uses the same
synthetic series and the same test hours. A different series could give a different result.
```
