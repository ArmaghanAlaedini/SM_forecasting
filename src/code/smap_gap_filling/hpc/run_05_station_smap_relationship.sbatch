#!/bin/bash
# run_05_station_smap_relationship.sbatch
#
# 05: IEM station soil water versus SMAP at the station pixels (monthly means
# per year, and the lag of the station soil water behind SMAP).
# The first run reads the SMAP columns of every complete table from 03 with
# 4 processes and caches them (a few minutes). Later runs use the cache, which
# is rebuilt automatically when a complete table changed.
#
# Submit from the project root (logs go to logs/ there; create it once with mkdir -p logs):
#     cd "$PROJECT"        (your project folder, the one that holds src/)
#     sbatch src/code/smap_gap_filling/hpc/run_05_station_smap_relationship.sbatch
#
#SBATCH --job-name=smap05_station
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
# If your jobs on Nova need a partition or an account, remove one # from these lines and edit them.
##SBATCH --partition=nova
##SBATCH --account=YOUR_GROUP

set -eo pipefail
source "$SLURM_SUBMIT_DIR/src/code/smap_gap_filling/hpc/env_nova.sh" python

python src/code/smap_gap_filling/05_station_smap_relationship.py

echo "Finished: $(date)"
