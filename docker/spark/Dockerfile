# apache/spark's python3 image ships no numpy, which pyspark.ml imports on
# both driver and executors — this thin layer is the PRD §4.2 contingency.
FROM apache/spark:3.5.8-java17-python3

USER root
RUN pip3 install --no-cache-dir 'numpy<2' 'pandas>=2,<2.3' 'shap>=0.46,<0.48' 'pyarrow>=15'
USER spark
