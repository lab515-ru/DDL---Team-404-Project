# EPFL-RLC zero-shot scoring of the exported models (clips are made by inference/run_gifs.sh)
cd $P/code
rm -f $P/logs/epfl_score.out
python inference/epfl_score.py --device cuda > $P/logs/epfl_score.out 2>&1
