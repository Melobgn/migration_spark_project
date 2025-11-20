from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
from pyspark.sql import SparkSession

# rendre src/ importable
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pandas.pipeline_pandas import PipelineConfig, PandasSalesPipeline
from src.pyspark.pipeline_pyspark import PySparkSalesPipeline


def test_pandas_vs_pyspark_equivalence():
    cfg_pandas = PipelineConfig.from_yaml("settings_pandas.yaml")
    cfg_spark = PipelineConfig.from_yaml("settings_pyspark.yaml")

    spark = (
        SparkSession.builder.appName("test_migration").master("local[2]").getOrCreate()
    )

    try:
        pandas_pipe = PandasSalesPipeline(cfg_pandas, verbose=False)
        spark_pipe = PySparkSalesPipeline(cfg_spark, spark, verbose=False)

        df_pandas = pandas_pipe.run(save=False)
        df_spark = spark_pipe.run(save=False).toPandas()

        sort_cols = ["date", "city", "channel"]
        df_pandas = df_pandas.sort_values(sort_cols).reset_index(drop=True)
        df_spark = df_spark.sort_values(sort_cols).reset_index(drop=True)

        pd.testing.assert_frame_equal(df_pandas, df_spark, check_dtype=False)
    finally:
        spark.stop()
