# The IAG atlas's water: spring days against July days

A note on one sentence that is easy to misread. `docs/solar_fit_plan.md` §4s says of the
IAG VIS atlas:

> The days also differ in water (7.5-13 mm against 20-25 mm in ERA5) and temperature
> (279-287 K against 296 K).

This does **not** compare a measured or fitted water column with ERA5. Both ranges are
ERA5's. The comparison is between two groups of observing days: the five in March-April
against the four in July.

## What the numbers are

The IAG VIS atlas (`spvis`, Reiners et al. 2016, A&A 587, A65) co-adds 1190 scans from nine
days of 2014. Each day has its own ERA5 profile at 11 UTC over Göttingen
(`data/profiles/iag2014/goettingen_<date>T1100.csv`). The water is the vertical
precipitable water in each profile's header; the temperature is that of its lowest layer.

| Day | Scans | ERA5 water (mm) | Lowest-layer T (K) |
|---|---|---|---|
| 2014-03-07 | 220 | 8.70 | 279.3 |
| 2014-03-10 | 170 | 7.50 | 286.3 |
| 2014-04-16 | 50 | 9.47 | 280.6 |
| 2014-04-17 | 280 | 9.15 | 282.5 |
| 2014-04-20 | 190 | 13.03 | 287.1 |
| 2014-07-11 | 100 | 24.44 | 295.5 |
| 2014-07-17 | 60 | 20.52 | 296.7 |
| 2014-07-22 | 50 | 24.69 | 295.8 |
| 2014-07-23 | 70 | 22.84 | 296.3 |

"7.5-13 mm" and "279-287 K" are the five spring days (910 scans, 76% of the co-add).
"20-25 mm" and "296 K" are the four July days (280 scans, 24%). The scan-weighted mean
vertical column is 12.8 mm.

The NIR setting has the same split on its own six days: 3.6-12.2 mm on five days from
February to 6 June, and 20.8 mm on 2014-06-07.

## Why it matters

- **One atmosphere cannot represent the co-add.** The atlas averages spectra taken through
  water columns that differ by about a factor of three and temperatures that differ by
  10-17 K. The mean of several transmissions is not the transmission of the mean column,
  so a single-atmosphere fit gets the strong water lines wrong.
- **The lines are also smeared in velocity.** Each 10-scan package was shifted into the
  solar frame before averaging, so its telluric lines sit at minus the Sun-observer radial
  velocity: -0.3 to -0.7 km/s in March-April, about 0 in July.
- **Measured cost.** Fitted as one atmosphere (2014-04-17) at one velocity, the corrected
  atlas was 1.94% rms from Baker, Blake & Reiners 2020's telluric-free IAG atlas at
  telluric pixels, in the 15-window pilot (`docs/iag_pilot_baker_score.json`).

## What was done

`tellurix.CoaddedTelluricModel` (`coadd.py`) fits the atlas as the weighted mean of nine
per-day models. Each day uses its own ERA5 profile and hour-long nodes, each node with its
own weight, air mass and velocity (`scripts/make_iag_coadd.py` writes
`data/profiles/iag2014/coadd_vis.json`). All days share the fitted parameters, so a fitted
water scale multiplies every day's column and keeps ERA5's day-to-day ratios.

In the pilot the co-add took the telluric-pixel score against Baker from 1.94% to 1.55%,
and the deep-pixel score from 3.70% to 2.94%. The full method, the schedule assumption and
the atlas-wide results are in `docs/solar_fit_plan.md` §4s.

## What it is not

The fit is not disagreeing with ERA5 about how much water there was. That is a different
issue, the boundary-layer water of the Kitt Peak files 4 and 5
(`docs/solar_fit_plan.md`, the pinned `H2O_LOW` fix promoted 2026-11-09).

## Suggested wording

Where the sentence is quoted, for example in the paper draft:

> The days also differ in water (7.5-13 mm in March-April against 20-25 mm in July,
> ERA5 vertical columns) and in near-surface temperature (279-287 K against 296 K).
