# Weather forecast comparison across synthetic series

The data is simulated. Every series comes from the same generator, `data_loader.generate_synthetic_weather`, with a different data seed. The training seed is the same for every series. These results say nothing about real weather.

The data seeds, training seed and epochs are the defaults in `compare_data_seeds.py`. They were chosen before the full comparison had been run.

## Reproduce the comparison

```bash
.venv/bin/python compare_data_seeds.py
```

## Results

Not recorded yet: the full comparison has not been run. Run the command above twice, check that both reports match, then replace this paragraph with the printed report, including any series where the LSTM did not have lower error.
