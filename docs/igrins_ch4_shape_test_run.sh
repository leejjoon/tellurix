#!/bin/bash
# Paired test: CH4 and N2O constant vs AFGL midlatitude-winter shape, same ERA5
# column, layering and everything else. $1 = constant|afgl|usstd (afgl = midlatitude
# winter), $2 = GPU.
cd /home/jjlee/work/lblrtm
D=data/corrected/igrins/ch4_shape_test
case $1 in afgl) PROFILE=$D/dct_2018_era5_afgl_ch4_n2o.csv;; usstd) PROFILE=$D/dct_2018_era5_usstd_ch4_n2o.csv;; *) PROFILE=$D/dct_2018_era5_constant.csv;; esac
SPECS=""; for f in 20181220_0033 20181220_0035 20181220_0039 20181220_0045 20181220_0063 20181220_0084 20181220_0090 20181220_0094 20181220_0100 20181220_0108; do SPECS="$SPECS data/igrins/$f/SDCK_$f.spec.fits"; done
CUDA_VISIBLE_DEVICES=$2 UV_CACHE_DIR=.uv-cache uv run python scripts/fit_igrins_standard.py --spec $SPECS \
  --profile $PROFILE --stellar data/stellar/a0v_payne_zero_hk.npz --vsini-kms 150 --blaze none \
  --orders 73,74,75,76,77,78,79,88 --output-dir $D/$1_k > $D/$1_k.log 2>&1 || echo "FAILED $1"
echo "done $1"
