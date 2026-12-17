"""Shared paths and constants for the flash-drought project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
GRID = ROOT / "data" / "grid"
OUT = ROOT / "outputs"
DOCS = ROOT / "docs"

DWD = "https://opendata.dwd.de/climate_environment/CDC/grids_germany/daily"
DWD_CRS = "EPSG:31467"            # Gauss-Krüger zone 3, the 1 km DWD grid
YEARS = list(range(1991, 2026))
CLIM = (1991, 2020)               # reference period for percentiles
CROPS = ("wheat", "maize")        # DWD soil moisture under winter wheat and maize
DEPTH = "0-60"                    # root-zone layer, cm
PENTADS = 73                      # 5-day steps per year (the last one takes 5 or 6 days)

YIELD_CROPS = ("ww", "wb", "sb", "rye", "triticale", "oats", "wrape", "silage_maize", "grain_maize",
               "sugarbeet", "potat_tot")      # Thünen codes; grain maize only to 2021
MAIN_CROPS = ("ww", "wb", "wrape", "silage_maize")

VG250 = RAW / "vg250" / "DE_VG250.gpkg"
