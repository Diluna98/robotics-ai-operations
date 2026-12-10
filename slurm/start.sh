#!/bin/sh
set -eu
# Local, isolated development demonstration. Do not expose Slurm ports.
mkdir -p /run/munge /var/log/slurm /var/spool/slurmctld /var/spool/slurmd /etc/munge /etc/slurm
chmod 0700 /etc/munge
if [ ! -s /etc/munge/munge.key ]; then
  (umask 077; head -c 1024 /dev/urandom > /etc/munge/munge.key)
fi
chown -R munge:munge /etc/munge /run/munge
chown -R slurm:slurm /var/spool/slurmctld /var/log/slurm
chmod 0755 /var/spool/slurmd
# Fixed conservative virtual capacity, not a resource isolation guarantee.
cat > /etc/slurm/slurm.conf <<'CONF'
ClusterName=robotops-local
SlurmctldHost=slurmnode
SlurmUser=slurm
AuthType=auth/munge
CryptoType=crypto/munge
SelectType=select/cons_tres
SelectTypeParameters=CR_Core
ProctrackType=proctrack/linuxproc
TaskPlugin=task/none
JobAcctGatherType=jobacct_gather/none
SlurmdParameters=config_overrides
SlurmctldPidFile=/run/slurmctld.pid
SlurmdPidFile=/run/slurmd.pid
StateSaveLocation=/var/spool/slurmctld
SlurmdSpoolDir=/var/spool/slurmd
SlurmctldLogFile=/var/log/slurm/slurmctld.log
SlurmdLogFile=/var/log/slurm/slurmd.log
ReturnToService=2
SchedulerType=sched/builtin
MpiDefault=none
NodeName=slurmnode NodeHostname=slurmnode CPUs=2 RealMemory=512 State=UNKNOWN
PartitionName=local Nodes=slurmnode Default=YES MaxTime=00:10:00 State=UP
CONF
munged --force
slurmctld -D -f /etc/slurm/slurm.conf &
control=$!
slurmd -D -f /etc/slurm/slurm.conf &
worker=$!
trap 'kill "$worker" "$control" 2>/dev/null || true' INT TERM EXIT
wait "$control"
