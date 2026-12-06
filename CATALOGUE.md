# Catalogue

Every file in this repository, what it does, what it reads and writes, and how much of the thesis rests on
it. The column **numbers** counts the values printed in the thesis that are read from that script's
output, according to the thesis's manifest of numbers (`Thesis/numbers_sources.md` in the thesis sources).
A dash means that no printed value is read from the file's own output: it is a library, a runner, or a
check.

The last table maps each folder to the folder of the experiments archive it was copied from, which is the
path the thesis's manifests of numbers and figures use.

## pressure_dataset/

Two units each of BMP280, MS5607 and LPS22HB, temperature and pressure at about 5 Hz, and a pair of
magnetometers recorded by another group. Scripts read the recordings under `DATA_ROOT`.

### six_config/: six defence configurations against three adversaries (BMP280)

| script | what it does | reads | writes | numbers |
|---|---|---|---|---|
| `filter_data.py` | applies the wavelet notch to the BMP280 recordings | BMP280 recordings | `data_filtered/` | — |
| `filter_data_hybrid.py` | wavelet notch followed by fine quantization | BMP280 recordings | `data_filtered_hybrid/` | — |
| `filter_data_hybrid_coarse.py` | wavelet notch followed by coarse quantization | BMP280 recordings | `data_filtered_hybrid_coarse/` | — |
| `train_adversary.py` | random forest and 1-D CNN on the unfiltered and the notch-filtered streams | recordings, `data_filtered/` | `evaluation_summary.txt`, feature caches | 6 (the three `train_adversary*` scripts together) |
| `train_adversary_hybrid.py` | random forest, 1-D CNN and 1-D ResNet on the unfiltered, notch-filtered and hybrid streams; defines the networks and the reference feature extractor `win_feats` that later scripts import | recordings, `data_filtered*/` | `evaluation_summary_expanded.txt`, feature caches | see above |
| `train_adversary_standalone_qt.py` | the same three adversaries on quantization alone, fine and coarse | recordings | `evaluation_summary_standalone_qt.txt` | see above |
| `verify_claims.py` | recomputes the feature importances and the distortion (mean absolute error) of the six configurations | recordings, feature caches | `verification_output.txt` | 3 |

### sweeps/: quantization-step grids

| script | what it does | reads | writes | numbers |
|---|---|---|---|---|
| `sweep_quantization_extended.py` | BMP280: 14 × 16 grid of temperature and pressure steps, quantization alone and after the wavelet notch; random-forest accuracy and distortion per cell. Defines `win_feats_opt`, the feature extractor of every later sweep | BMP280 recordings | `extended_sweep_results.csv` | 3 |
| `sweep_ms5607_extended.py` | the same grid on the MS5607 | MS5607 recordings | `ms5607_extended_sweep_results.csv` | 3 |
| `sweep_lps22hb_extended.py` | the same grid on the LPS22HB | LPS22HB recordings | `lps22hb_extended_sweep_results.csv` | 3 |
| `sweep_magnetometer.py` | quantization-step sweep on the magnetometer pair, chronological split, and the accuracy against hours of training data | magnetometer recordings | `magnetometer_sweep_results.csv`, `magnetometer_required_data_analysis.csv` | 8 |
| `analyze_required_data.py` | adversary accuracy against the hours of training data, three pressure sensors | pressure recordings | `required_data_analysis.csv` | 15 |

### audits/: the split

| script | what it does | reads | writes | numbers |
|---|---|---|---|---|
| `audit_split_methodology.py` | BMP280 grid cells under a random split, a random split with a guard band, a chronological split and leave-one-session-out | BMP280 recordings, `sweeps/sweep_quantization_extended.py` | `split_methodology_results.csv` | 4 |
| `audit_temporal_position.py` | adversary accuracy by fifth of each recording, in time | as above | `temporal_position_results.csv` | 7 |

### revalidation/: the pressure results rechecked

| script | what it does | reads | writes | numbers |
|---|---|---|---|---|
| `apx_pipeline.py` | library shared by every later evaluation: flat-window guard, level features, calibration constants estimated on training sessions, the hybrid defence, leave-one-session-out, the persistent observer, the aligned-stream check, effective accuracy and recall | — | — | — |
| `revalidate_sweeps_multiseed.py` | the three published grids again with eight seeds and leave-one-session-out; first reproduces every published cell | recordings, `sweeps/*.py`, their result CSVs | `<SENSOR>_multiseed.jsonl` | 18 |
| `sweep_dT_fine.py` | the temperature step in 0.01 °C increments | recordings | `<SENSOR>_dT_fine.jsonl` | 6 |
| `sweep_dT_phase.py` | the temperature step with the absolute level shifted, to separate a sensor property from a grid coincidence | recordings | `<SENSOR>_dT_phase.jsonl` | 4 |
| `sweep_dT_fixed.py` | the temperature step with exactly flat windows zeroed before demeaning | recordings | `<SENSOR>_dT_fixed.jsonl` | 16 |
| `sweep_2d_fixed.py` | a reduced joint grid with the same guard | recordings | `<SENSOR>_2d_fixed.jsonl` | 13 |
| `sweep_full_fixed.py` | the complete 448-cell grid with the same guard | recordings | `<SENSOR>_full_fixed.jsonl` | 3 |
| `audit_dp_reversal.py` | additive noise against the hybrid at equal distortion: a noise-trained adversary per window and the persistent observer over M windows | recordings, `sweeps/*.py` | `dp_reversal_audit*.csv` | 125 |
| `calibrated_pipeline.py` | the evaluation with the units' offsets left in the stream: four calibration modes, shape and level features, per window, persistent observer, aligned streams | recordings | `<SENSOR>_calibrated.jsonl` | 52 |
| `revalidate_six_config_nn.py` | the CNN and ResNet of `six_config/` with a validation split, against the protocol that reads the best epoch on the test set | recordings, `six_config/train_adversary_hybrid.py` | `six_config_nn_revalidation*.csv` | 15 |
| `revalidate_magnetometer.py` | the magnetometer operating points over four chronological holdouts and 5 to 30 h of training | magnetometer recordings, `sweeps/sweep_magnetometer.py` | `magnetometer_revalidation.csv` | 30 |
| `ms5607_compensation_branch.py` | the MS5607 recomputed from its raw ADC counts with the second-order compensation removed, forced or corrected | MS5607 recordings | `ms5607_compensation_branch.csv` | 4 |
| `check_feature_equivalence.py` | compares the two feature extractors (`win_feats`, `win_feats_opt`) feature by feature | recordings | `feature_equivalence.csv` | — |
| `paper_figures.py` | plotting code for the pressure-dataset figures; six thesis figures reuse it | the result files above | figures | — |

## multi_sensor_dataset/

Eighteen sensor models, two units each, logged on a Raspberry Pi in four sessions; the two units of
fifteen models exchange positions between the second and the third. Scripts read the sessions under
`raw/` in this folder and write their rows next to themselves.

### Libraries

| script | what it does |
|---|---|
| `campaign_data.py` | reads a session folder as the logger left it: runs, hourly parts, units, slots, noise floor, calibration segments |
| `campaign_eval.py` | features, windows and adversaries for a model with any number of channels and any rate |

### Evaluations

| script | what it does | writes | numbers |
|---|---|---|---|
| `prelim_pressure.py` | the three pressure pairs within session s01, leave-one-block-out | `prelim_<SENSOR>.jsonl` | 2 |
| `prelim_generic.py` | the fifteen other models within s01 | `prelim_<MODEL>.jsonl` | 1 |
| `prelim_rate.py` | a time-stamp-only adversary on the models that pace themselves, and whether resampling hides the rate | `prelim_rate.jsonl` | 3 |
| `cross_session.py` | train on one session, test on another, same layout (`identity`) | `xsess/` | 22 |
| `swap_eval.py` | across the position swap: `primary`, `reverse`, `primary04`, `primary04_all`, `postx`, `cross`, `cross_b` | `swap/<mode>/` | 31 |
| `swap_rate.py` | the time-stamp-only adversary across sessions and across the swap | `swap/rate.jsonl` | 7 |
| `frozen_eval.py` | every evaluation above with the quantization step set from each fold's training data only | `frozen/<eval>/` | 128 |
| `gain_calib.py` | the defence with an offset and gain calibration; `summarize` writes its table | `gain_calib/<eval>/`, `gain_calib_summary.md` | 27 |
| `period_control.py` | how much of a number trained across the swap can come from slot and period alone | `period_control/<mode>/`, `period_control_summary.md` | 28 |
| `step_sweep.py` | the quantization step swept from 12σ to 20σ | `step_sweep/<eval>/`, `step_sweep*_summary.md` | 22 |
| `vote_observer.py` | an observer that votes over per-window predictions, against the one that averages features | `vote/<eval>/` | 28 |
| `vote_gain.py` | the vote observer on the gain-calibrated streams | `vote_gain/<eval>/` | 5 |
| `rate_control.py` | the six self-paced models on a common time grid, with an interpolation-only baseline and swapped rates | `rate_control/<eval>/` | 11 |
| `signature_profile.py` | what each model's fingerprint is: rail, level against shape, feature family, wavelet band, importances, before and after the defence | `signature/profiles/` | 52 |
| `step_importance.py` | what the forest reads on the four step-sensitive models at each step | `step_importance/profiles/`, summary, figures | 47 |
| `step_importance_shape.py` | the same with shape features only | `step_importance/profiles_shape/`, summary, figures | — |
| `step_centred.py` | quantization bins centred on the calibrated level | `step_centred/profiles/`, `step_centred_summary.md` | 29 |
| `neural_adversary.py` | a 1-D CNN and a 1-D ResNet on the same windows as the forest, three seeds | `neural/<eval>/nn_<MODEL>.jsonl` | 48 |
| `neural_gates.py` | which defended cells the networks are trained and read on | `neural/gate_table_phase<N>.tsv` | — |
| `neural_rate.py` | the networks with the sample rate taken out of the stream | `neural/rate/` | 8 |
| `das_obfuscation.py` | the random gain and offset of Das et al. as a second baseline | `das_obfuscation/`, `das_obfuscation_summary.md` | 13 |
| `seed_spread.py` | the fixed defence over five forest seeds | `seed_spread/`, `seed_spread_summary.md` | 12 |
| `agg_utility.py` | error of block means on the pressure dataset, hybrid against Gaussian noise | `agg_utility/agg_utility_<SENSOR>.csv` | 7 |
| `flat_by_session.py` | share of exactly flat temperature windows per session and unit, pressure dataset | `flat_by_session/flat_<SENSOR>.csv` | 2 |
| `firmware_sizes/measure_firmware_sizes.sh` | compiles the three Arduino builds and records flash and static RAM from the linker | `firmware_sizes/firmware_sizes.tsv` | 9 |

### Reading rules and tables

Scripts that turn stored rows into cells and tables. They are here because an evaluation imports their
rules or because the thesis cites a file they write.

| script | reads | writes | why it is here |
|---|---|---|---|
| `summarize_prelim.py` | `prelim_<SENSOR>.jsonl` | `prelim_pressure_summary.md` | imported by `summarize_xsess.py` |
| `summarize_xsess.py` | `xsess/` | `xsess_summary.md` | imported by `summarize_swap.py` |
| `summarize_swap.py` | `swap/`, `xsess/` | `swap_summary.md` | `seed_spread.py` imports its `cell` rule: one fold's row as raw and effective accuracy, per-class recall and a collapse flag |
| `summarize_neural.py` | gate tables and `neural/` | `neural_summary.md`, `neural_cells.tsv` | `neural_rate.py` imports its reading rule; the thesis cites `neural_cells.tsv` |
| `summarize_neural_rate.py` | `neural/rate/` | `neural_rate_summary.md`, `neural_rate_cells.tsv` | the thesis cites `neural_rate_cells.tsv` |

### Runners

Shell scripts that record the order in which the long jobs were run. Each changes to this folder and calls
the Python scripts above; `PY` selects the interpreter (two queues fix it to `/usr/bin/python3`). `run_neural_rate.sh` stops unless its plan file
(`NEURAL_RATE_PLAN.md`, not included) is committed in git and unchanged.

| script | runs |
|---|---|
| `swap/run_queue.sh`, `swap/run_queue_s04.sh`, `swap/run_reverse_host.sh` | `swap_eval.py`, `swap_rate.py` |
| `frozen/run_frozen.sh`, `frozen/run_cross.sh` | `frozen_eval.py` with its self-checks; the modes trained across the swap |
| `gain_calib/run_gain_rest.sh` | `gain_calib.py` |
| `step_sweep/run_queue.sh`, `step_sweep/run_queue_holders.sh` | `step_sweep.py` |
| `vote/run_vote.sh` | `vote_observer.py` |
| `rate_control/run_rate.sh` | `rate_control.py` |
| `signature/run_signature.sh` | `signature_profile.py` |
| `step_importance/run_queue.sh`, `run_reverse.sh`, `run_shape_queue.sh` | `step_importance.py`, `step_importance_shape.py` |
| `step_centred/run_queue.sh`, `step_centred/run_same.sh` | `step_centred.py` |
| `run_neural_gates.sh`, `run_neural_defended.sh`, `run_neural_rate.sh` | `neural_adversary.py`, `neural_gates.py`, `neural_rate.py` |
| `das_obfuscation/run_queue.sh` | `das_obfuscation.py` |
| `seed_spread/run_queue.sh`, `seed_spread/run_split.sh` | `seed_spread.py` |

## acquisition/

| path | what it is | numbers |
|---|---|---|
| `sensorlog/` | the logger of the multi-sensor dataset, a Python package run on the Raspberry Pi as `python3 -m sensorlog`: `cli.py` and `service.py` (commands, a session that resumes after a reboot or power cut), `session.py` (one run), `scheduler.py` (one thread per I²C bus), `writer.py` and `rows.py` (CSV parts and row format), `compress.py` and `durable.py` (writes that survive a power cut), `recover.py`, `config.py` and `state.py` (the rig and which unit sits where), `bus.py`, `clock.py`, `power.py`, `scan.py`, `report.py`, `driver.py` | 10 |
| `sensorlog/drivers/` | one driver per sensor model: ADXL343, AGS02MA, APDS9960, BMP280, ENS160, LIS3DH, LIS3MDL, LPS22HB, LTR390, MLX90393, MS5607, MSA311, SGP40, TMAG5273, TSL2591, VCNL4040, VEML7700, VL53L0X | — |
| `campaign.toml` | the rig as the logger was given it: buses, multiplexer channels, addresses, rates | — |
| `arduino_wavelet/arduino_filters/` | Arduino UNO firmware for two BMP280 with the on-device filters, wavelet filters included; `generic_arduino_filters/` is its sensor-agnostic variant | 8 (both firmware folders) |
| `arduino_wavelet/pi_receiver/receiver.py` | reads the firmware's serial protocol on the Pi and writes the CSV recordings (6-field protocol) | 6 (the BMP280 recordings) |
| `arduino_quantizing/arduino_filters/generic_arduino_filters/` | the later firmware: the wavelet filters removed, quantization and the other non-reversible filters kept | see above |
| `arduino_quantizing/pi_receiver/receiver.py` | receiver for the later firmware (8-field protocol, raw values beside the filtered ones) | see above |
| `pressure_pi_loggers/LPS22HB_noise_log.py` | logs the LPS22HB pair on the Pi's I²C bus | 4 (the MS5607 and LPS22HB recordings) |
| `pressure_pi_loggers/MS5607_noise_log.py`, `MS5611_noise_log.py` | log the MS5607 pair, raw ADC counts and compensated values; the second applies the MS5611's coefficients | see above |

## benchmarks/

| path | what it is | numbers |
|---|---|---|
| `c_filters/` | C99 port of the eighteen filters: `src/` (`filters.c`, `wavelet.c`, `butterworth.c`, `median.c`, `savgol.c`, `wiener.c`, `utils.c`, `mem_tracker.c`), `include/filters.h`, `Makefile`, `benchmark.c` (timing harness) | 5 |
| `c_filters/test_validation.py` | checks every C filter's output against the Python reference | — |
| `c_filters/compare_benchmarks.py` | Python against C timings, side by side | — |
| `c_filters/deploy_pi.py` | copies the C sources to a Raspberry Pi, builds and runs them there | — |
| `python_filters/benchmark_filters.py` | the Python reference filters (`SensorFilter`) and their timing harness | — |
| `python_filters/benchmark_parallel.py` | two filter streams at once, Python | — |
| `runtime/run_all_benchmarks.py` | deploys and runs the CPython, C and MicroPython benchmarks on the Pi and collects the results | 18 |
| `runtime/benchmark_parallel.c` | two filter streams at once, C with pthreads | see above |
| `runtime/upython_benchmark.py`, `upython_benchmark_parallel.py` | the filters in pure Python for MicroPython, one and two streams | see above |
| `runtime/memory_profile.py`, `upython_mem_profile.py`, `python_minimal_import_mem.py` | memory use of the three runtimes, measured the same way | 2 |

## Where each folder comes from

| here | experiments archive |
|---|---|
| `pressure_dataset/six_config/` | `12. May/28May/` |
| `pressure_dataset/sweeps/` | `13. June/4Jun/extended_sweep/`, `13. June/18Jun/` |
| `pressure_dataset/audits/` | `14. July/25Jul/` |
| `pressure_dataset/revalidation/` | `15. Sep/9Sep/` |
| `multi_sensor_dataset/` | `16. Oct/22Oct/` |
| `acquisition/sensorlog/`, `acquisition/campaign.toml` | `hardware/sensorlog/`, `hardware/campaign.toml` |
| `acquisition/arduino_wavelet/` | `11. Apr/16-23April/` |
| `acquisition/arduino_quantizing/` | `11. Apr/30Apr/` |
| `acquisition/pressure_pi_loggers/` | `9. Feb/19Feb/` |
| `benchmarks/c_filters/`, `benchmarks/python_filters/` | `10. Mar/3-19Mar/` |
| `benchmarks/runtime/` | `10. Mar/26March/` |
