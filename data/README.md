# Earthquake catalogues

## EarthquakeNPP California benchmarks

The five *_catalog.csv files are unmodified copies from Weixi Tian, Samuel Stockman, Chengxiang Zhan, Maximilian Werner and Yongxian Zhang, [Flexible Seismology-Informed Neural Point Processes Improve Earthquake Forecasting](https://doi.org/10.5281/zenodo.25077525), Datasets.zip, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The hashes match configs/*.json. These files are the inputs for run.py.

## Regional catalogues

Separate processed research inputs, not configured targets for run.py. The California benchmark weights and scores do not apply to these CSVs. Preserve the source attribution and consult the original providers for reuse terms.

| File | Provider | Events including initial history |
|---|---|---:|
| regional/socal.csv | [Southern California Seismic Network / SCEDC](https://scedc.caltech.edu/) | 19,253 |
| regional/italy.csv | [INGV ISIDe](https://doi.org/10.13127/ISIDE) | 14,651 |
| regional/jma.csv | [Japan Meteorological Agency](https://www.data.jma.go.jp/eqev/data/bulletin/) | 8,894 |
| regional/nz.csv | [GeoNet New Zealand](https://www.geonet.org.nz/), South Island study window | 19,932 |

Regional CSVs contain study subsets with local magnitude scales. In regional/metadata.json, dates delimit calibration (initial history), train, validation and test in that order, including the left endpoint and excluding the right. time_days is relative to the first date. mc is the minimum magnitude. Longitude and latitude are degrees. Projected x and y are east and north offsets in km from lon and lat, using 111.32 km per degree of latitude and longitude scaled by the cosine of the reference latitude. vertices_km describes the study boundary in these coordinates. The CSVs retain tied times and original split assignments.
