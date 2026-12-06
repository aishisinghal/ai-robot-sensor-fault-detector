# Dataset setup

## Source

Use the original Case Western Reserve University Bearing Data Center files:

- Normal baseline recordings: https://engineering.case.edu/bearingdatacenter/normal-baseline-data
- 12 kHz drive-end fault recordings: https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data

Download and place these five original MATLAB `.mat` files in `data/raw/cwru/`:

| File | Meaning | Role |
|---|---|---|
| `97.mat` | Healthy bearing, 0 HP, about 1797 rpm | Training only |
| `98.mat` | Healthy bearing, 1 HP, about 1772 rpm | Held-out evaluation |
| `105.mat` | 0.007 in inner-race fault, 0 HP | Held-out evaluation |
| `118.mat` | 0.007 in ball fault, 0 HP | Held-out evaluation |
| `130.mat` | 0.007 in outer-race fault centered at 6:00, 0 HP | Held-out evaluation |

Create `data/raw/cwru/` if it does not exist. Keep the numeric file names unchanged. The app reads the drive-end accelerometer channel (key usually ends in `_DE_time`) from each file. The source also records fan-end/base acceleration and motor RPM, but this first version uses one clearly identified channel to keep the analysis manageable.

The source documents normal/fault status, fault location, seeded fault diameter, load, and approximate motor speed. The decimal fault diameter is an experimental defect size, not a probability or severity score assigned by this model.

## Data rights

The CWRU Data Center is the original source and should be cited in reports and demonstrations. Its pages provide experimental data but do not present a clear general-purpose redistribution license. Download from the source and check its current terms before republishing the raw `.mat` files. This repository intentionally excludes raw recordings.
