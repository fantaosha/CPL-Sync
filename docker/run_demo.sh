#!/bin/bash
# Run CPL-Sync (and the bundled SE-Sync for comparison) on the bundled 2D g2o datasets, then summarize.
DATASETS=${DATASETS:-"ais2klinik city10000 CSAIL intel kitti_00 kitti_02 kitti_05 kitti_06 kitti_07 kitti_08 kitti_09 M3500 M3500a M3500b M3500c manhattan"}
ALGS=${ALGS:-"CPL SE"}
TIMEOUT=${TIMEOUT:-300}
OUT=/tmp/cpl_runs; mkdir -p $OUT
for ds in $DATASETS; do
  for alg in $ALGS; do
    echo "[demo] running $alg-Sync on $ds ..."
    timeout $TIMEOUT CPL-Sync /opt/cpl-sync/data/2D/$ds.g2o $alg > $OUT/${ds}__${alg}.log 2>&1
    echo "[demo]   exit=$?  $(grep -E 'Total elapsed computation time:' $OUT/${ds}__${alg}.log)"
  done
done
python3 /opt/cpl-sync/docker/summarize.py $OUT
