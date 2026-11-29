#!/bin/bash
# usage: run.sh ARM FILE GPU -- O3 pilot: refit_lowcol_1990 recipe on the O3 window ranges,
# profile swapped for profiles/kp1990_ARM.csv, species lists from the production scans.
set -u
cd /home/jjlee/work/lblrtm
A=$1; F=$2; G=$3
D=data/corrected/solar/pilot_o3_1990
O=$D/$A
mkdir -p $O
AM=$([ $F = 4 ] && echo 4.73 || echo 1.985)
LOW=$([ $F = 4 ] && echo -1.5703 || echo -0.4659)
for R in 1876:2236 2686:3226 3436:3496 3946:4066 4636:4696 4876:4936; do
  V1=${R%:*}; V2=${R#*:}
  XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=$G PYTHONUNBUFFERED=1 .venv/bin/python scripts/fit_fts_batch.py \
    --spectrum /home/jjlee/work/differentiable_stellar_spectroscopy/data/atlases/nso/telluric_near_ir/ftsspec_901218_$F.txt \
    --profile $D/profiles/kp1990_$A.csv --scan-profile data/profiles/kitt_peak_19901218_era5_afgl.csv \
    --airmass $AM \
    --o2-cia --line-coupling --stellar-broadening --telluric-from-clean-pixels \
    --line-strength-table data/line_strength/step3_iter1.npz \
    --lower-column-species H2O --lower-column-depth-km 1.0 --pin H2O_LOW=$LOW \
    --v1 $V1 --v2 $V2 \
    --output-dir $O --summary $O/f${F}_$V1.json --record $O/f${F}_$V1.h5 \
    >> $O/f$F.log 2>&1
  echo "done $A f$F $V1 exit $?" >> $D/status
done
