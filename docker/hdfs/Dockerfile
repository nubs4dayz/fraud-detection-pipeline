# Thin HDFS image built from the official Apache Hadoop binary distribution.
#
# Why not apache/hadoop from Docker Hub: those images are amd64-only, which
# forces qemu emulation on Apple Silicon and makes the namenode unusably slow.
# Apache publishes native aarch64 tarballs, so we assemble our own image and
# stay on the official distribution (documented deviation from PRD §4.2).
FROM eclipse-temurin:11-jre-jammy

ARG HADOOP_VERSION=3.3.6
ARG TARGETARCH

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    case "${TARGETARCH}" in \
      arm64) suffix="-aarch64" ;; \
      *)     suffix="" ;; \
    esac; \
    curl -fSL "https://archive.apache.org/dist/hadoop/common/hadoop-${HADOOP_VERSION}/hadoop-${HADOOP_VERSION}${suffix}.tar.gz" \
      | tar -xz -C /opt; \
    mv "/opt/hadoop-${HADOOP_VERSION}" /opt/hadoop; \
    rm -rf /opt/hadoop/share/doc

ENV HADOOP_HOME=/opt/hadoop \
    HADOOP_CONF_DIR=/opt/hadoop/etc/hadoop \
    PATH=/opt/hadoop/bin:/opt/hadoop/sbin:$PATH

COPY core-site.xml hdfs-site.xml /opt/hadoop/etc/hadoop/
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
