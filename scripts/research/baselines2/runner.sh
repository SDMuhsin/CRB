#!/usr/bin/env bash
# baselines2 job queue: launches queued jobs on free GPU-0 slices (our launchers only; guard enforced by launchers).
# queue.txt lines: ID|POOL(comma slice prefixes)|DEP (regex that must match a line in a drv file, or -)|CMD with @SL@
# state: done.txt holds IDs already launched (guard-refused launches are retried).
Q=/path/to/scratch/baselines2/logs/queue; L=/path/to/scratch/baselines2/logs
declare -A FULL=([bef7a31e]=bef7a31e-4317-582c-a97d-75e9e429441c [6ec7b494]=6ec7b494-8fdc-5531-8226-d8b3ea71838a
                 [475dbed1]=475dbed1-782f-5c45-ae0c-1d2507268638 [12daede5]=12daede5-c316-57d7-bd83-a55c417864cd)
echo $$ > $Q/runner.pid; touch $Q/done.txt
busy(){ ps -eo args | grep -q "^bash ./launch_[a-z_0-9]*.sh $1"; }
while true; do
  [ -f $Q/STOP ] && { echo "$(date '+%F %T') STOP file -> exit" >> $Q/runner.log; exit 0; }
  while IFS='|' read -r id pool dep cmd; do
    [ -z "$id" ] && continue; [[ "$id" == \#* ]] && continue
    grep -qx "$id" $Q/done.txt && continue
    if [ "$dep" != "-" ]; then cat $L/*/*.drv 2>/dev/null | grep -Eq "$dep" || continue; fi
    for s in ${pool//,/ }; do
      f=${FULL[$s]}; busy $f && continue
      c=${cmd//@SL@/$f}; d=$(dirname ${c%% *})
      echo "$(date '+%F %T') LAUNCH $id on $s: $c" >> $Q/runner.log
      (cd $d && setsid nohup bash -c "$c" >/dev/null 2>&1 &)
      sleep 40
      if ! busy $f; then   # launcher gone within 40 s = guard refusal (or immediate failure, see guard.log/drv)
        echo "$(date '+%F %T') REFUSED $id (guard) -> retry later" >> $Q/runner.log
      else echo "$id" >> $Q/done.txt; fi
      break
    done
  done < $Q/queue.txt
  sleep 60
done
