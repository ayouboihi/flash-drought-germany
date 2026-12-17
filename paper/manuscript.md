---
title: "Flash droughts are lengthening on German cropland, but onset speed does not add to yield losses"
author: "Ayoub Oihi (Independent researcher, Schwetzingen, Germany; ayouboihi9@gmail.com)"
---

# Abstract

Flash droughts, droughts that develop within a few weeks, are widely expected to threaten crops more than slowly developing droughts because plants and farmers have little time to adjust. We test this expectation for Germany. Flash droughts were detected at 1 km on all cropland from daily modelled root-zone soil moisture under winter wheat and maize (DWD, 1991–2025) and linked to yields of winter wheat, winter barley, rapeseed and silage maize in 396 districts. Under maize, the share of seasons with a flash drought rose from 38 % (1991–2007) to 51 % (2008–2025) and the time spent in flash drought per season doubled from 13 to 27 days; under wheat the increase (13 to 21 days) was not significant. Gradient-boosted models with crop-stage predictors reproduced district yield anomalies of unseen years for maize (R² 0.35; national r 0.87) but only weakly for winter crops (R² ≤ 0.11). At equal soil dryness and heat in the sensitive crop stage, district-years with a flash drought had the same yield anomaly as those with a slowly developing drought (maize +0.6 percentage points, 90 % interval −0.7 to +2.0), and removing onset-speed predictors did not reduce model skill. Losses were driven by how dry and hot it became during flowering and grain filling, not by how fast the soil dried. Under six CMIP6 models (SSP2-4.5, 2046–2055), flash droughts would affect about half of all seasons (wheat 51 %, maize 53 %), severe dryness in the sensitive stage would roughly double (wheat 19 → 41 %, maize 16 → 39 % of years), and drought-related yield losses would about double, from 1.4–2.1 % to 2.8–4.6 % per year. Drought early warning for German agriculture should therefore track soil-moisture deficits in sensitive stages rather than onset speed alone.

**Keywords:** flash drought; soil moisture; crop yield; Germany; machine learning; SHAP; CMIP6

# 1. Introduction

Flash droughts develop within weeks, when a lack of rain coincides with high evaporative demand (Otkin et al., 2018). Because they leave little time to respond, they are usually described as particularly harmful for agriculture, and their global frequency is projected to rise as onset speeds up under warming (Christian et al., 2021; Yuan et al., 2023). Germany has seen several severe drought years recently: 2018 and 2019 formed an exceptional two-year drought in Central Europe (Hari et al., 2020), and 2018 cut cereal and maize production across Northern and Central Europe (Beillouin et al., 2020). Whether the *speed* at which such droughts develop matters for yields, beyond their intensity, has rarely been tested at the district scale in Europe.

Two things make such a test hard. Flash and slow droughts differ in more than speed: flash droughts often come with heat, and slow droughts often reach lower soil moisture. A naive comparison mixes these effects. In addition, crop sensitivity depends on the stage: winter wheat is most sensitive around flowering and grain filling, maize around flowering (Webber et al., 2018).

Here we (i) map flash droughts at 1 km on German cropland for 1991–2025 and test for trends, (ii) quantify their effect on district yields with stage-resolved predictors, comparing flash and slow droughts at equal dryness and heat, and (iii) estimate how drought frequency may change around 2030 and 2050 with an emulator of the soil-moisture model driven by six CMIP6 models.

# 2. Data and methods

## 2.1 Soil moisture and flash-drought detection

We used the daily 1 km plant-available soil water (0–60 cm, % of available water capacity) that the German Weather Service models under winter wheat and under maize with the AMBAV/BFM water-balance model for 1991–2025 (DWD Climate Data Center). Daily fields were averaged to pentads (73 per year). For each cell and pentad, percentiles were computed against the 1991–2020 values of the same pentad and its two neighbours (90 values, mid-rank). Following Ford and Labosier (2017) and Yuan et al. (2019), a flash drought starts when the percentile falls from at least 40 to at most 20 within four pentads (≥ 5 percentile points per pentad) and stays at or below 20 for at least three pentads; it ends when the percentile rises above 20. Only onsets between April and October were counted. All other pentads at or below the 20th percentile were classed as slow (conventional) drought. Cells were weighted by their cropland share (ESA WorldCover 2021, class 40; Zanaga et al., 2022) when aggregating to districts or nationally.

Trends were tested per cell with the Mann–Kendall test and the false-discovery-rate correction recommended by Wilks (2016), and nationally on the cropland-weighted series; we also compared 1991–2007 with 2008–2025.

## 2.2 Yields

District yields of 11 crops for 1979–2021 come from the harmonised Thünen dataset on 2020 district boundaries (Duden et al., 2024), extended to 2025 with table 41241-01-03-4 of the Regionalstatistik. Two districts whose boundaries changed (Eisenach, Hanau) were dropped, leaving 396. Crop areas, reported only in census years, were interpolated and used as weights. The yield anomaly is the relative deviation from a robust (Huber-weighted) quadratic trend fitted per district and crop over 1979–2025. We analysed winter wheat, winter barley and winter rapeseed (driven by soil moisture under wheat) and silage maize (soil moisture under maize).

## 2.3 Predictors by crop stage

Crop stages per district and year were derived from the DWD phenology network (annual reporters): the median date of each phase among stations within 60 km of the district centroid, or the national median of the year plus the district's mean offset where fewer than three stations reported. Winter wheat stages were 1 March to shooting, shooting to heading, heading to milk ripeness, and milk to yellow ripeness; maize stages ran from emergence to growth in height, tasselling, milk and wax ripeness. For each stage and for the whole season we computed the cropland-weighted mean share of flash and slow drought, the minimum and mean soil-moisture percentile, the mean daily maximum temperature, the number of hot days (Tmax ≥ 30 °C) and the rainfall sum (HYRAS, 1 km), plus the soil-moisture percentile at the start of the season.

## 2.4 Yield models and the test of onset speed

Per crop we trained XGBoost (Chen and Guestrin, 2016) and, as a baseline, ridge regression. Validation was leave-one-year-out (the model for a year never sees that year) and leave-one-federal-state-out. We report R², RMSE and the detection of loss years (anomaly < −10 %). Predictor contributions were computed with SHAP (Lundberg and Lee, 2017) and grouped into flash drought, slow drought, soil-moisture level, heat and rain.

The effect of onset speed was tested in two ways. First, an ablation: the leave-one-year-out skill with and without the flash and slow drought predictors. Second, a matched comparison: among district-years whose soil moisture in the sensitive stage (wheat and rapeseed: flowering; barley: grain filling; maize: flowering) fell below the 10th percentile, those with a flash drought in that stage (≥ 30 % of cropland) were compared with the others within bins of the stage minimum percentile (0–3, 3–6, 6–10) and stage Tmax terciles. Differences were averaged over bins with at least 20 cases on each side; 90 % intervals come from a bootstrap over years.

## 2.5 Outlook for 2030 and 2050

CMIP6 models do not provide soil moisture comparable to the DWD model. We therefore calibrated a pentad bucket model per district on the district-mean DWD soil moisture of 1991–2020: evaporative demand follows a Hargreaves-type function of extraterrestrial radiation and Tmax with a seasonal crop coefficient; actual evapotranspiration declines with soil water; rain is scaled by an effectiveness factor and storage is capped. The six parameters per district and the shared crop coefficient were fitted jointly with gradient descent (PyTorch). Monthly changes of Tmax (additive) and precipitation (ratio) between 2010–2014 and 2029–2033 ("2030") or 2049–2053 ("2050") were taken from six bias-adjusted NEX-GDDP-CMIP6 models (ACCESS-CM2, EC-Earth3, GFDL-ESM4, MPI-ESM1-2-HR, MRI-ESM2-0, UKESM1-0-LL; Thrasher et al., 2022) under SSP2-4.5 and SSP5-8.5, applied to the observed 1991–2020 weather and run through the emulator. Flash droughts and severe dryness in the sensitive stage (at least three pentads below the 10th percentile; wheat: pentads 29–40, maize: 37–48) were counted with the same rules, with percentiles relative to the emulated baseline. Drought-related yield losses (the negative part of the soil-moisture, rain and drought SHAP groups) were scaled by the change in severe-dryness frequency, a first-order estimate that holds yield sensitivity and crop calendars fixed.

# 3. Results

## 3.1 Flash droughts on German cropland, 1991–2025

Flash droughts were common: in an average season 37 % (wheat) to 45 % (maize) of cropland went through at least one, mostly with onset between April and July (Fig. 1a). The years with the most widespread flash droughts were 2007 (dry April), 2018–2020, 2022 and 2023; 2001, 2002 and 2004 had almost none. Under maize, the share of seasons with a flash drought rose from 38 % in 1991–2007 to 51 % in 2008–2025, and the time spent in flash drought from 13 to 27 days per season (Kendall τ = 0.23, p = 0.048; Mann–Whitney p = 0.025). Under wheat the time rose from 13 to 21 days but the change was not significant (p = 0.19). The increase was widespread, strongest in the north-west and in eastern Bavaria (Fig. 2), but no individual cell trend survived the false-discovery-rate correction: 35 years are short for a hazard this variable, and the increase is concentrated in 2018–2023.

## 3.2 Yield models

For silage maize the models captured the year-to-year variation well: leave-one-year-out R² 0.35 for XGBoost (ridge 0.31), with the area-weighted national anomaly correlated at r = 0.87, and half of the district loss years detected. For winter crops the skill was low (wheat R² 0.11, barley 0.05, rapeseed below zero), although the national anomaly of wheat was still correlated with the prediction (r = 0.47). Leave-one-state-out skill was higher (maize R² 0.47, wheat 0.37) because other districts of the same year are seen in training. The most important predictors were rainfall and soil moisture around maize flowering, and Tmax during stem elongation, flowering and grain filling for the winter crops.

## 3.3 Does onset speed matter?

It did not, beyond dryness and heat. In the matched comparison, flash-drought district-years differed from slow-drought district-years at the same dryness and heat by +0.6 percentage points for maize (90 % interval −0.7 to +2.0), +0.4 for wheat (−3.9 to +3.3), +0.8 for barley (−3.7 to +5.8) and −0.2 for rapeseed (−12 to +8; Fig. 3a). Removing the onset-speed predictors left the leave-one-year-out R² unchanged (maize 0.35 vs 0.35, wheat 0.11 vs 0.11; Fig. 3b). Correspondingly, the flash-drought predictors carried only 5–7 % of the SHAP importance. In the main loss years, losses were attributed to rain deficit and low soil moisture (maize 2018: −20 %; 2022: −18 %) and, for wheat, to heat and rain (2003: −13 %; 2018: −12 %; Fig. 4).

## 3.4 Outlook

The emulator reproduced DWD soil moisture closely (calibration r 0.96; test 2021–2025 rmse 9–10 percentile-equivalent units, r 0.97; seasonal anomaly r 0.92–0.93; Table S1). Applied to 1991–2020 weather, it detected flash droughts as often as the DWD product under wheat (37 % vs 37 % of seasons, cell-level agreement 75 %, yearly r 0.89) and slightly less often under maize (40 % vs 45 %, yearly r 0.82); severe dryness in the sensitive stage matched well (wheat 19 % vs 19 %, maize 16 % vs 15 %). Future changes are therefore reported relative to the emulated baseline.

Under SSP2-4.5 the median of six models raised the share of seasons with a flash drought to 49 % by 2030 and 51 % by 2050 under wheat (baseline 37 %; 2050 model range 42–66 %) and to 50 % and 53 % under maize (baseline 40 %; range 45–68 %) (Fig. 5a, b). Severe dryness in the sensitive stage rose more: under wheat from 19 % to 33 % (2030) and 41 % (2050; range 24–85 %), under maize from 16 % to 30 % and 39 % (range 22–73 %). The increase was widespread; it was largest in the west and centre (district median +25 percentage points in North Rhine-Westphalia, Hesse and Thuringia) and smallest in the east, where severe dryness is already common (+13 to +17 points in Saxony, Brandenburg, Saxony-Anhalt and Mecklenburg-Western Pomerania) (Fig. 5c). SSP5-8.5 gave similar flash-drought frequencies (wheat 52 %, maize 56 % by 2050) but smaller increases of severe dryness (32 % and 37 %), because the models project more rain in April–June under that scenario (median ratio 1.10–1.14 in April–May and 0.89 in June, against 0.96–1.00 and 0.79 under SSP2-4.5), which offsets the stronger warming (mean +1.9 K vs +1.4 K in daily maximum temperature by 2050).

Scaled by the change in severe dryness, mean drought-related yield losses roughly doubled by 2050 under SSP2-4.5: winter wheat from 1.4 % to 2.8 % per year (model range 1.7–5.6 %), winter barley from 1.6 % to 3.2 %, rapeseed from 1.9 % to 3.8 % and silage maize from 2.1 % to 4.6 % (2.5–8.5 %) (Fig. 5d). Because onset speed added no loss beyond dryness and heat (Section 3.3), the growing frequency of flash droughts matters for yields mainly through the dryness it brings to the sensitive stage. The spread between models is larger than the difference between scenarios, and the winter-crop losses inherit the weak skill of their yield models.

# 4. Discussion

Our results support the view that flash droughts are becoming more frequent and longer in Central Europe, in line with global assessments (Christian et al., 2021; Yuan et al., 2023), but they qualify the idea that the speed of onset itself is what makes them harmful to crops. In German districts, a fast onset did not add to yield losses once the depth of the soil-moisture deficit and the heat in the sensitive stage were accounted for. Flash droughts still matter, but through the deficits and heat they bring, and only when these hit flowering or grain filling. A flash drought in April under winter wheat, as in 2007, cost little.

This has a practical consequence. Early-warning systems that flag rapid soil drying are useful because they buy time, but the warning that matters for yields is whether the deficit will reach critical levels at the sensitive stage. Stage-aware soil-moisture percentiles, which can be computed operationally from the DWD product used here, are a better target than onset speed alone.

The contrast between maize and winter crops matches earlier European work: maize depends on summer rain and is directly exposed to summer drought, whereas winter wheat has largely completed its growth before the driest weeks and is more sensitive to heat around flowering (Webber et al., 2018). The weak skill for winter crops shows that drought and heat explain only part of their losses; frost, waterlogging, pests and rain at harvest also matter and are not in our predictors.

**Limitations.** Soil moisture is modelled, not observed, although it is the product used operationally for German agriculture. District yields average over farms, soils and varieties, and irrigation is not resolved. The matched comparison controls for dryness and heat but not for every co-occurring condition, and the interval for rapeseed is wide because flash droughts during its flowering were rare. The outlook relies on monthly change signals applied to observed weather, so changes in rainfall variability and in crop calendars or varieties are not included.

# 5. Conclusions

Flash droughts on German cropland have become more frequent and longer since 1991, significantly so under maize. Yet the speed of onset added nothing to yield losses once dryness and heat in the sensitive crop stage were accounted for. For German agriculture, the question is not only how fast a drought develops, but how deep it gets and when.

# CRediT authorship contribution statement

**Ayoub Oihi:** Conceptualization, Methodology, Software, Formal analysis, Investigation, Data curation, Visualization, Writing – original draft, Writing – review and editing.

# Declaration of competing interest

The author declares no competing interests.

# Funding

This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

# Data availability

All input data are open (DWD Climate Data Center, Thünen-Institut, Regionalstatistik, ESA WorldCover, NEX-GDDP-CMIP6, BKG). Code and derived data: https://github.com/ayouboihi/flash-drought-germany; interactive map: https://ayouboihi.github.io/flash-drought-germany/.

# Declaration of generative AI and AI-assisted technologies in the writing process

During the preparation of this work the author used Claude (Anthropic) to write analysis code and to draft and edit the text. After using this tool, the author reviewed and edited the content as needed and takes full responsibility for the content of the published article.

# References

Beillouin, D., Schauberger, B., Bastos, A., Ciais, P., Makowski, D., 2020. Impact of extreme weather conditions on European crop production in 2018. Philos. Trans. R. Soc. B 375, 20190510. https://doi.org/10.1098/rstb.2019.0510

Chen, T., Guestrin, C., 2016. XGBoost: A scalable tree boosting system. In: Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp. 785–794. https://doi.org/10.1145/2939672.2939785

Christian, J.I., Basara, J.B., Hunt, E.D., Otkin, J.A., Furtado, J.C., Mishra, V., Xiao, X., Randall, R.M., 2021. Global distribution, trends, and drivers of flash drought occurrence. Nat. Commun. 12, 6330. https://doi.org/10.1038/s41467-021-26692-z

Duden, C., Nacke, C., Offermann, F., 2024. German yield and area data for 11 crops from 1979 to 2021 at a harmonized spatial resolution of 397 districts. Sci. Data 11, 95. https://doi.org/10.1038/s41597-024-02951-8

Ford, T.W., Labosier, C.F., 2017. Meteorological conditions associated with the onset of flash drought in the Eastern United States. Agric. For. Meteorol. 247, 414–423. https://doi.org/10.1016/j.agrformet.2017.08.031

Hari, V., Rakovec, O., Markonis, Y., Hanel, M., Kumar, R., 2020. Increased future occurrences of the exceptional 2018–2019 Central European drought under global warming. Sci. Rep. 10, 12207. https://doi.org/10.1038/s41598-020-68872-9

Lundberg, S.M., Lee, S.-I., 2017. A unified approach to interpreting model predictions. Adv. Neural Inf. Process. Syst. 30, 4765–4774.

Otkin, J.A., Svoboda, M., Hunt, E.D., Ford, T.W., Anderson, M.C., Hain, C., Basara, J.B., 2018. Flash droughts: A review and assessment of the challenges imposed by rapid-onset droughts in the United States. Bull. Am. Meteorol. Soc. 99, 911–919. https://doi.org/10.1175/BAMS-D-17-0149.1

Thrasher, B., Wang, W., Michaelis, A., Melton, F., Lee, T., Nemani, R., 2022. NASA Global Daily Downscaled Projections, CMIP6. Sci. Data 9, 262. https://doi.org/10.1038/s41597-022-01393-4

Webber, H., Ewert, F., Olesen, J.E., Müller, C., Fronzek, S., Ruane, A.C., et al., 2018. Diverging importance of drought stress for maize and winter wheat in Europe. Nat. Commun. 9, 4249. https://doi.org/10.1038/s41467-018-06525-2

Wilks, D.S., 2016. "The stippling shows statistically significant grid points": How research results are routinely overstated and overinterpreted, and what to do about it. Bull. Am. Meteorol. Soc. 97, 2263–2273. https://doi.org/10.1175/BAMS-D-15-00267.1

Yuan, X., Wang, L., Wu, P., Ji, P., Sheffield, J., Zhang, M., 2019. Anthropogenic shift towards higher risk of flash drought over China. Nat. Commun. 10, 4661. https://doi.org/10.1038/s41467-019-12692-7

Yuan, X., Wang, Y., Ji, P., Wu, P., Sheffield, J., Otkin, J.A., 2023. A global transition to flash droughts under climate change. Science 380, 187–191. https://doi.org/10.1126/science.abn6301

Zanaga, D., Van De Kerchove, R., Daems, D., De Keersmaecker, W., Brockmann, C., Kirches, G., et al., 2022. ESA WorldCover 10 m 2021 v200 [dataset]. Zenodo. https://doi.org/10.5281/zenodo.7254221
