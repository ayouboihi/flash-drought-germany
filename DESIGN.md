# Flash droughts and crop yields in Germany — design

## Question

1. **Where and how often** do flash droughts hit German cropland (1991–2025), and are they becoming more frequent?
2. **How much yield** do they cost (winter wheat, maize, winter barley, rapeseed) compared with slowly developing drought and heat, and does the **timing** (crop stage) matter?
3. **What to expect** around 2030 and 2050 under CMIP6 warming?

A flash drought is a drought that develops in a few weeks instead of months (Otkin et al., 2018). The years 2018 and 2022 are the reference cases in Germany.

## Data (all open, no account needed)

| Data | Use | Resolution |
|---|---|---|
| DWD soil moisture under winter wheat and maize (AMBAV/BFM, % plant-available water, 0–60 cm), 1991–2025 | flash-drought detection | 1 km, daily |
| DWD HYRAS daily Tmax, precipitation, radiation, humidity | heat and water-balance predictors | 1 km / 5 km, daily |
| DWD FAO reference evapotranspiration | evaporative demand | 1 km, daily |
| DWD phenology (winter wheat, maize: emergence, heading, harvest) | crop stages per region and year | stations |
| Thünen harmonised yields and areas, 11 crops, 397 Kreise, 1979–2021 (Duden et al., 2024) | target | Kreis, yearly |
| Regionalstatistik 41241-01-03-4 (yields 2022–2025) | extend the target to 2025 | Kreis, yearly |
| VG250 (BKG) | Kreis boundaries | vector |
| ESA WorldCover 2021 | cropland mask (Kreis means only over cropland) | 10 m → 1 km |
| MODIS NDVI / LST (Planetary Computer) | vegetation response, early warning | 500 m–1 km, 8–16 days |
| NEX-GDDP-CMIP6 (pipeline from urban-heat-2030) | future Tmax, precipitation, radiation, humidity | 0.25°, daily |

Soil-moisture files are 133 MB per crop and year: they are streamed, reduced to pentad (5-day) 1 km fields over cropland and to Kreis means, then deleted (disk space).

## Method

**Flash-drought events (1 km, pentads).** Pentad (5-day) soil-moisture percentiles against 1991–2020. Onset when the percentile falls from ≥ 40 to ≤ 20 within ≤ 4 pentads and stays ≤ 20 for ≥ 3 pentads, with onset April–October (Ford and Labosier, 2017; Yuan et al., 2019). Slow droughts: the same low percentile reached more slowly. Per cell and year: number, onset pentad, duration, severity. Trend 1991–2025: Mann–Kendall with false-discovery-rate correction; frequency per decade.

**Yield impact (Kreis, yearly).** Yield anomaly = yield minus a robust trend per Kreis and crop (LOESS/Huber, technological progress). Predictors per Kreis and year, aggregated over cropland and by crop stage (from DWD phenology): flash and slow drought days, minimum soil moisture, hot days (Tmax ≥ 30 °C), precipitation, evaporative demand, NDVI anomaly. Models:
- XGBoost + SHAP: which stress, and in which stage, explains the losses;
- a sequence model (LSTM/TCN, PyTorch) on weekly weather and soil moisture of the season;
- baseline: linear model with the same predictors.
Validation is **leave-one-year-out** (the 2018 model never sees 2018) and **leave-region-out** (spatial blocks of Kreise). Skill: R² and RMSE of the anomaly, and hit rate for loss years (anomaly < −10 %).

**Outlook 2030 / 2050.** CMIP6 has no comparable soil moisture. A simple daily bucket water-balance model (precipitation − evapotranspiration from Tmax/radiation/humidity) is calibrated against DWD soil moisture 1991–2020 and driven by the ten NEX-GDDP-CMIP6 models (SSP2-4.5, SSP5-8.5) → change in flash-drought frequency per Kreis, and expected yield loss with the trained model (ensemble median and model range, as in urban-heat-2030).

## Outputs

- 1 km maps: flash-drought frequency 1991–2025, trend, onset season;
- Kreis maps: yield loss attributable to flash drought for wheat and maize, risk 2030/2050;
- interactive web map (GitHub Pages) and paper (target: *Agricultural and Forest Meteorology*, *Environmental Research Letters* or *Weather and Climate Extremes*).

## Risks

- Yield statistics after 2021 must come from Regionalstatistik (guest download in parts) and be harmonised to the 2020 Kreis boundaries.
- AMBAV soil moisture is a model, not an observation; check against ESA CCI soil moisture and the UFZ drought monitor.
- Twenty-odd years with drought per Kreis is a small sample: leave-year-out validation and simple models first.
