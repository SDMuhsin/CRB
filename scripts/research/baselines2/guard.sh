# source'd by launchers: refuse to start if MemAvailable - NEED_GB < 60 GB (coordinator rule 2026-11-11)
mem_guard() {  # $1 = expected host GB of the job, $2 = tag
  local avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ $((avail - $1)) -lt 60 ]; then
    echo "$(date '+%F %H:%M:%S') GUARD REFUSED $2: MemAvailable ${avail} GB - need $1 GB < 60 GB" | tee -a /path/to/scratch/baselines2/logs/guard.log
    exit 3
  fi
  echo "$(date '+%F %H:%M:%S') guard ok $2: avail ${avail} GB need $1 GB" >> /path/to/scratch/baselines2/logs/guard.log
}
