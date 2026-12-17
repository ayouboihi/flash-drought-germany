# Flash droughts and crop yields in Germany

**Do droughts that develop within weeks hurt German harvests more than slow ones — and how often will they come?**
Flash droughts on all German cropland at 1 km, 1991–2025, their effect on wheat, barley, rapeseed and maize yields
in 396 districts, and an outlook for 2030 and 2050 under six CMIP6 models.

**[Interactive map](https://ayouboihi.github.io/flash-drought-germany/)** · paper draft in [`paper/`](paper/)

![Flash droughts and yield anomalies](outputs/fig1_timeseries.png)

## Main results

- **Flash droughts are getting longer.** Under maize, the share of seasons with a flash drought rose from 38 % (1991–2007)
  to 51 % (2008–2025) and the time spent in flash drought per season doubled (13 → 27 days; Mann–Whitney p = 0.03).
  Under winter wheat the rise (13 → 21 days) is not significant. 2007, 2018–2020, 2022 and 2023 stand out.
- **Speed of onset does not cost extra yield.** At the same soil dryness and heat in the sensitive crop stage, Kreis-years
  with a flash drought had the same yield anomaly as those with a slowly developing drought (maize +0.6 pp, 90 % range
  −0.7 to +2.0; wheat +0.4 pp). Dropping the onset-speed predictors does not lower model skill. What matters is
  *how dry* and *how hot* it gets, and *when*.
- **Yield models** (XGBoost, tested on years they never saw): silage maize R² 0.35, national loss years well captured
  (r = 0.87); winter crops are harder (R² ≤ 0.11) because frost, pests and wet harvests also drive their losses.
  In 2018, rain deficit and dry soil explain most of the −20 % maize loss; heat and rain most of the −12 % wheat loss.
- **Outlook 2050 (SSP2-4.5, median of 6 CMIP6 models)**: flash droughts in about half of all seasons (wheat 37 → 51 %, maize 40 → 53 %), severe dryness in the sensitive stage roughly doubles (wheat 19 → 41 %, maize 16 → 39 %), and drought-related yield losses about double (winter wheat 1.4 → 2.8 %, silage maize 2.1 → 4.6 % per year). Model spread is larger than the scenario difference; see [`outputs/outlook_summary.csv`](outputs/) and Fig. 5.

![Fast vs slow onset](outputs/fig3_onset_speed.png)

## Data (all open, no account needed)

| Data | Use |
|---|---|
| DWD soil moisture under winter wheat and maize (AMBAV/BFM, 0–60 cm, % plant-available water), daily 1 km, 1991–2025 | flash-drought detection |
| DWD HYRAS Tmax and precipitation, daily 1 km | heat and rain predictors, emulator |
| DWD phenology (annual reporters) | crop stages per district and year |
| Thünen harmonised district yields 1979–2021 (Duden et al., 2024, CC BY 4.0) + Regionalstatistik 41241-01-03-4 (2022–2025) | yield anomalies |
| ESA WorldCover 2021 | cropland mask and weights |
| NEX-GDDP-CMIP6 (6 models, SSP2-4.5 / SSP5-8.5) | future climate signals |
| VG250 (BKG) | district boundaries |

## Method

1. **Detection** (`04`): pentad soil-moisture percentiles per 1 km cell vs 1991–2020. A flash drought falls from ≥ 40th
   to ≤ 20th percentile within 20 days and stays there ≥ 15 days, onset April–October (Ford & Labosier 2017; Yuan et al.
   2019). Other dry pentads count as slow drought. Trends: Mann–Kendall with FDR, period comparison (`12`).
2. **Yields** (`02`): relative anomaly from a robust quadratic trend per district and crop.
3. **Predictors** (`05`–`07`): flash/slow-drought share, soil-moisture level, Tmax, hot days and rain per crop stage
   (stages from DWD phenology), cropland-weighted per district.
4. **Models** (`08`, `08b`): XGBoost + SHAP and ridge, validated leave-one-year-out and leave-one-state-out;
   matched comparison of flash vs slow droughts at equal dryness and heat; ablation without onset-speed predictors.
5. **Outlook** (`09`–`11`): a pentad bucket model calibrated per district on DWD soil moisture (test 2021–2025:
   r = 0.97) is driven by observed weather with monthly CMIP6 change signals; flash droughts and severe dryness in the
   sensitive stage are counted with the same rules.

## Run

```bash
./run.sh scripts/01_soil_moisture.py       # ~9 GB streamed, ~1 GB kept
./run.sh scripts/02_yields.py
./run.sh scripts/03_grid.py
./run.sh scripts/04_flash_drought.py
./run.sh scripts/05_phenology.py
./run.sh scripts/06_weather.py
./run.sh scripts/07_features.py
./run.sh scripts/08_models.py && ./run.sh scripts/08b_flash_effect.py
ENV=torchenv ./run.sh scripts/09_emulator.py
./run.sh scripts/10_cmip6.py
ENV=torchenv ./run.sh scripts/11_outlook.py
./run.sh scripts/12_trends.py && ./run.sh scripts/13_figures.py && ./run.sh scripts/14_webmap.py
./run.sh -m pytest tests
```

The two yield files have to be downloaded by hand (the sites block scripts): `Final_data.csv` from
[OpenAgrar](https://www.openagrar.de/receive/openagrar_mods_00092044) into `data/raw/thuenen/`, and table
41241-01-03-4 (flat-file CSV, last 4 years) from [Regionalstatistik](https://www.regionalstatistik.de) into
`data/raw/regionalstatistik/`.

## Limitations

- Soil moisture is a model product (DWD AMBAV/BFM), not an observation.
- District yields mix all farms and varieties; winter-crop losses also depend on frost, pests and harvest weather.
- The outlook uses monthly change signals (delta method): changes in day-to-day variability are not represented,
  and yield sensitivity and crop calendars are held fixed.
- 35 years is a short record for trends in an event this variable.

## Licence

Code MIT. Data remain under their own licences (DWD and Thünen: CC BY 4.0).
