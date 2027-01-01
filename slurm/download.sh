#!/bin/bash
# Resumable Hugging Face download into ~/.cache/huggingface. usage: slurm/download.sh <repo> [exclude globs...]
# Plain HTTP, not Xet: it writes to disk as it goes and resumes a partial file after an interruption.
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_DISABLE_PROGRESS_BARS=1
R=$1; shift; date
for i in $(seq 1 30); do
  if $HOME/venvs/py312/bin/hf download "$R" --max-workers 4 ${1:+--exclude "$@"}; then echo "DONE $R"; date; exit 0; fi
  echo "attempt $i failed, resuming in 30 s"; sleep 30
done
exit 1
