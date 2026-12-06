# Anti-Fingerprinting Filters for IoT Sensor Data: code

The code behind the master's thesis *Anti-Fingerprinting Filters for IoT Sensor Data: Implementation,
Privacy–Utility Trade-offs, and Adversarial Evaluation* (University of Padova, Department of
Mathematics, academic year 2025–2026): the scripts that analysed the two datasets, the code that
recorded them, and the runtime benchmarks of the filters.

Two units of one sensor model give data streams that a classifier can tell apart. The thesis asks which
filtering on the device removes that fingerprint and what it costs in accuracy of the readings. The
defence it studies is a wavelet notch (db4, every detail band set to zero) followed by quantization.

[`CATALOGUE.md`](CATALOGUE.md) lists every file with what it reads, what it writes and how many of the
thesis's printed numbers rest on it.

## Layout

| folder | contents |
|---|---|
| `pressure_dataset/` | analysis of three pressure sensor pairs (BMP280, MS5607, LPS22HB) and a magnetometer pair: the six-configuration evaluation, the quantization sweeps, the checks on the split, and the revalidation whose results the thesis reports |
| `multi_sensor_dataset/` | analysis of eighteen sensor models recorded in four sessions with a position swap between the second and the third |
| `acquisition/` | the code that recorded the data: the multi-sensor logger for the Raspberry Pi, the Arduino firmware with the on-device filters, the serial receivers and the first Pi loggers |
| `benchmarks/` | a C99 port of the filters, the Python reference, and the timing and memory benchmarks for CPython, C and MicroPython |

## Data

The recordings and the result files are not in this repository; they are available on request.

- Scripts under `pressure_dataset/` read recordings below a data root. Set `THESIS_DATA_ROOT`, or put the
  recordings in `data/` at the top of the repository. The folders below it keep the names they have in
  the data archive: `11. Apr/16-23April/data` and `12. May/21May/data` (BMP280), `9. Feb/19Feb/ms5607`,
  `9. Feb/19Feb/lps22hb`, `11. Apr/30Apr/external_data/cleaned_data` (magnetometers).
- Scripts under `multi_sensor_dataset/` read the session folders as the logger wrote them, under
  `multi_sensor_dataset/raw/`: `s01`, `s02`, `s03_swapped`, `s04_swapped` and the two calibration
  segments.
- A script writes its results next to itself, and later scripts read them from there.

## Running

The analyses ran on Python 3.14 with numpy, scipy, pandas, scikit-learn, PyWavelets, joblib and
matplotlib, and PyTorch for the neural adversaries. The logger needs smbus2 on the Pi, the serial
receivers pyserial, the benchmark scripts paramiko, scp and psutil. There is nothing to install: each
script is run directly.

```bash
python pressure_dataset/sweeps/sweep_quantization_extended.py
python pressure_dataset/revalidation/calibrated_pipeline.py BMP280
python multi_sensor_dataset/frozen_eval.py primary BMP280 TSL2591
python multi_sensor_dataset/seed_spread.py summarize --seeds 1,2,3,4
```

The sweeps run in parallel processes and take from minutes to several hours. The shell scripts under
`multi_sensor_dataset/` record the order of the long runs; in all but two of them `PY` selects the interpreter.

The benchmark scripts connect to a Raspberry Pi over SSH. The host and user are constants at the top of
`benchmarks/runtime/run_all_benchmarks.py` and `benchmarks/c_filters/deploy_pi.py`; the password is read
from the environment variable `PI_PASS`.

## What is not here

This repository leaves out the test suites of the analysis code and of the logger, the scripts that
generate the thesis's numbers, tables and figures from the result files, the scripts that only write
summary tables from stored rows, and plotting scripts whose figures the thesis does not use.

One result the thesis cites has no script of its own: the temperature step of 0.2500001 °C on the BMP280
was computed interactively. Its rows have the format that
`pressure_dataset/revalidation/revalidate_sweeps_multiseed.py` writes.

Three scripts under `multi_sensor_dataset/` check git before they run. `run_neural_defended.sh` and
`summarize_neural.py` read a gate table only when it is committed and unchanged. `run_neural_rate.sh`
asks the same of its plan file, `NEURAL_RATE_PLAN.md`, which is not included.

## Use of generative AI

Generative AI tools assisted in writing and reviewing this code. The thesis declares their use in its
appendix "Use of Artificial Intelligence"; what follows is the part of that declaration that concerns
the code.

- Anthropic's Claude, through Claude Code, from January to November 2026 (Claude Fable 5.1 and, from
  9 November 2026, Fable 5.2; earlier versions of Opus before July 2026). It assisted in writing and
  reviewing the analysis scripts of both datasets and the logger of the multi-sensor one.
- Google's Antigravity, on the Gemini 3.1 Pro and Gemini 3.8 Flash models, until July 2026. It assisted
  in analysing the pressure dataset and in writing the scripts for that analysis.

I decided what each script had to do, ran it and checked what came out. No data were generated by AI.
The experiments, the rigs and the claims are mine: I read every output, kept what I judged correct,
and I answer for everything in this repository.

For publication, the comments in these files were edited and this README and the catalogue were
prepared with Claude in December 2026.

## Licence

The code is under the MIT licence (see `LICENSE`). `acquisition/sensorlog/drivers/vl53l0x.py` is a port of
Adafruit's VL53L0X library and keeps that library's MIT notice.
