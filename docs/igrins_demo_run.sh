#!/bin/bash
# Paper I IGRINS demonstration rerun (2026-11-28): DCT 2018-12-20, 10 A0V frames,
# ERA5 profile with AFGL midlatitude-winter CH4 and N2O shapes, sequence air masses.
# $1 = seq_h | seq_k | base | cpl, $2 = GPU.
cd /home/jjlee/work/lblrtm
D=data/corrected/igrins/era5_midlat
PROFILE=data/profiles/dct_2018_era5_midlat_ch4n2o.csv
FRAMES="20181220_0033 20181220_0035 20181220_0039 20181220_0045 20181220_0063 20181220_0084 20181220_0090 20181220_0094 20181220_0100 20181220_0108"
specs() { S=""; for f in $FRAMES; do S="$S data/igrins/$f/SDC$1_$f.spec.fits"; done; echo $S; }
fit() { # band orders flag outdir
  ORD=""; [ -n "$2" ] && ORD="--orders $2"
  CUDA_VISIBLE_DEVICES=$GPU UV_CACHE_DIR=.uv-cache uv run python scripts/fit_igrins_standard.py --spec $(specs $1) \
    --profile $PROFILE --stellar data/stellar/a0v_payne_zero_hk.npz --vsini-kms 150 --blaze none \
    $ORD $3 --output-dir $D/$4 > $D/$4.log 2>&1 || echo "FAILED $4"
  echo "done $4"
}
GPU=$2
case $1 in
  seq_h) fit H "" "" seq_h;;
  seq_k) fit K "" "" seq_k;;
  base) fit H 111,112,113,114,115,124 "" base_h; fit K 86,87,88,89,90,91,92 "" base_k;;
  cpl) fit H 111,112,113,114,115,124 --line-coupling cpl_h; fit K 86,87,88,89,90,91,92 --line-coupling cpl_k;;
esac
