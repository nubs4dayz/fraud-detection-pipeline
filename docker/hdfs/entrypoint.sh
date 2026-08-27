#!/usr/bin/env bash
# Roles: "namenode" (formats on first boot) or "datanode".
set -euo pipefail

export HDFS_NAMENODE_USER=root HDFS_DATANODE_USER=root HDFS_SECONDARYNAMENODE_USER=root

role="${1:?usage: entrypoint.sh namenode|datanode}"

case "$role" in
  namenode)
    if [ ! -d /hadoop/dfs/name/current ]; then
      echo "formatting fresh namenode dir"
      hdfs namenode -format -force -nonInteractive
    fi
    exec hdfs namenode
    ;;
  datanode)
    exec hdfs datanode
    ;;
  *)
    exec "$@"
    ;;
esac
