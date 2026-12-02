#!/bin/bash
# ONE sequential chain. Never run two at once. Safe to rerun: finished recordings are skipped.
cd $P/data/mmptrack
for S in cafe_shop industry_safety lobby office retail; do
  python $P/code/data_prep/cache_mmp.py --zip training.zip --split train --scene $S --n 99 --every 5 --out cache5
  python $P/code/data_prep/cache_mmp.py --zip validation.zip --split validation --scene $S --n 99 --every 5 --out cache5
  echo "FINISHED scene $S"
done
echo "ALL DONE"
