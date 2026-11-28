# Data

## Source
NASA Prognostics Center of Excellence, **C-MAPSS turbofan engine degradation simulation**, subset **FD001**
(A. Saxena and K. Goebel, 2008, *Turbofan Engine Degradation Simulation Data Set*, NASA Ames Prognostics Data Repository).
FD001 has one operating condition and one fault mode (high-pressure compressor degradation).

## `raw/`
Put the three original files here (they are not modified by the notebook):

| File | Content |
|---|---|
| `train_FD001.txt` | 100 engines run to failure (20,631 rows) |
| `test_FD001.txt` | 100 engines cut off before failure (13,096 rows) |
| `RUL_FD001.txt` | true remaining useful life of each test engine at its last cycle |

The files have no header; the 26 column names (`unit`, `cycle`, 3 settings, 21 sensors) are added by `src/data.py`.

## `processed/`
Written by the notebook (section 17); do not edit by hand.

| File | Content |
|---|---|
| `train_preprocessed.csv.gz` | all training rows with every engineered feature, the targets (`RUL`, `RUL_capped`, `will_fail_in_30`) and a `split` column (`train` / `validation`, assigned by engine) |
| `test_preprocessed.csv.gz` | all test rows with the engineered features (no labels except through `RUL_FD001.txt`) |
| `test_last_cycle.csv` | the last cycle of each test engine with its official label: the rows used for the final evaluation |
| `feature_groups.json`, `sensor_groups.json` | which columns belong to which feature group, and which sensors are constant / active |
