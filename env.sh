source /pscratch/sd/l/leana_ab/perlmutter-class/dist_dl/bin/activate
export P=/pscratch/sd/l/leana_ab/perlmutter-class/project
export OUT=$SCRATCH/mvloc_runs
mkdir -p $OUT/ckpt $OUT/logs
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)${PYTHONPATH:+:$PYTHONPATH}"
