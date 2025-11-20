from __future__ import annotations

from glob import glob

from pyspark.sql import DataFrame, SparkSession, functions as F, types as T
from pyspark.sql.window import Window

from src.pandas.pipeline_pandas import PipelineConfig


# ===============================================
# Helpers
# ===============================================


def controle_bool_py(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if v is None:
        return False
    return str(v).strip().lower() in ("1", "true", "yes", "y", "t")


controle_bool_udf = F.udf(controle_bool_py, T.BooleanType())


def to_date_py(s: str) -> str:
    import datetime as _dt

    s = str(s)
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return _dt.datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    raise ValueError(f"Format de date non reconnu: {s}")


to_date_udf = F.udf(to_date_py, T.StringType())


# ===============================================
# Pipeline PySpark
# ===============================================


class PySparkSalesPipeline:
    def __init__(self, cfg: PipelineConfig, spark: SparkSession, verbose: bool = True):
        self.cfg = cfg
        self.spark = spark
        self.verbose = verbose
        self.save_outputs = True

        self.customers: DataFrame | None = None
        self.refunds: DataFrame | None = None
        self.orders: DataFrame | None = None
        self.per_order: DataFrame | None = None
        self.agg: DataFrame | None = None

        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)

    def _log(self, msg: str):
        if self.verbose:
            print(msg)

    # ---------------------------------------------------------
    def run(self, save: bool = True) -> DataFrame:
        self.save_outputs = save

        self._load_inputs()
        self._transform_customers()
        self._transform_refunds()
        self._transform_orders()
        self._build_per_order()
        self._join_customers_and_refunds()
        self._aggregate_daily_city_sales()

        if save and self.agg is not None:
            self._save_final_outputs(self.agg)

        return self.agg

    # ---------------------------------------------------------
    def _load_inputs(self):
        cfg = self.cfg
        in_dir = cfg.input_dir

        self.customers = (
            self.spark.read.option("header", True)
            .option("inferSchema", True)
            .csv(str(in_dir / "customers.csv"))
        )

        self.refunds = (
            self.spark.read.option("header", True)
            .option("inferSchema", True)
            .csv(str(in_dir / "refunds.csv"))
        )

        files = sorted(glob(str(in_dir / "orders_*.json")))
        if not files:
            raise FileNotFoundError("Aucun orders_*.json trouvé")

        self.orders = (
            self.spark.read.option("multiLine", True)
            .option("mode", "PERMISSIVE")
            .json(files)
        )

        self._log("Schéma des orders :")
        self.orders.printSchema()

    # ---------------------------------------------------------
    def _transform_customers(self):
        df = self.customers

        df = df.withColumn("is_active", controle_bool_udf("is_active"))
        df = df.withColumn("customer_id", F.col("customer_id").cast("string"))
        df = df.withColumn("city", F.col("city").cast("string"))

        self.customers = df

    # ---------------------------------------------------------
    def _transform_refunds(self):
        df = self.refunds

        df = df.withColumn("amount", F.expr("try_cast(amount as double)"))
        df = df.fillna({"amount": 0.0})
        df = df.withColumn("created_at", F.col("created_at").cast("string"))

        self.refunds = df

    # ---------------------------------------------------------
    def _transform_orders(self):
        df = self.orders

        df = df.filter(F.col("payment_status") == "paid")

        df = df.withColumn("item", F.explode("items"))
        df = df.select(
            "order_id",
            "customer_id",
            "channel",
            "created_at",
            F.col("item.qty").alias("item_qty"),
            F.col("item.unit_price").alias("item_unit_price"),
        )

        neg_df = df.filter(F.col("item_unit_price") < 0)
        if neg_df.count() > 0 and self.save_outputs:
            neg_df.write.mode("overwrite").option("header", True).csv(
                str(self.cfg.output_dir / "rejects_items_spark")
            )

        df = df.filter(F.col("item_unit_price") >= 0)

        w = Window.partitionBy("order_id").orderBy("created_at")
        df = (
            df.withColumn("rn", F.row_number().over(w))
            .filter(F.col("rn") == 1)
            .drop("rn")
        )

        self.orders = df

    # ---------------------------------------------------------
    def _build_per_order(self):
        df = self.orders

        df = df.withColumn("line_gross", F.col("item_qty") * F.col("item_unit_price"))

        per_order = df.groupBy("order_id", "customer_id", "channel", "created_at").agg(
            F.sum("item_qty").alias("items_sold"),
            F.sum("line_gross").alias("gross_revenue_eur"),
        )

        self.per_order = per_order

    # ---------------------------------------------------------
    def _join_customers_and_refunds(self):
        df = self.per_order

        df = df.join(
            self.customers.select("customer_id", "city", "is_active"),
            on="customer_id",
            how="left",
        )

        # FIX E712 → filter(F.col("is_active"))
        df = df.filter(F.col("is_active"))

        df = df.withColumn("order_date", to_date_udf(F.col("created_at")))

        refunds_sum = self.refunds.groupBy("order_id").agg(
            F.sum("amount").alias("refunds_eur")
        )
        df = df.join(refunds_sum, on="order_id", how="left").na.fill(
            {"refunds_eur": 0.0}
        )

        self.per_order = df

    # ---------------------------------------------------------
    def _aggregate_daily_city_sales(self):
        df = self.per_order

        agg = df.groupBy("order_date", "city", "channel").agg(
            F.countDistinct("order_id").alias("orders_count"),
            F.countDistinct("customer_id").alias("unique_customers"),
            F.sum("items_sold").alias("items_sold"),
            F.sum("gross_revenue_eur").alias("gross_revenue_eur"),
            F.sum("refunds_eur").alias("refunds_eur"),
        )

        agg = agg.withColumn(
            "net_revenue_eur", F.col("gross_revenue_eur") + F.col("refunds_eur")
        )

        agg = agg.withColumnRenamed("order_date", "date").orderBy(
            "date", "city", "channel"
        )

        self.agg = agg

    # ---------------------------------------------------------
    def _save_final_outputs(self, df):
        out_dir = self.cfg.output_dir
        sep = self.cfg.csv_sep

        df.write.option("header", True).option("delimiter", sep).mode("overwrite").csv(
            str(out_dir / "daily_summary_all")
        )

        dates = [row["date"] for row in df.select("date").distinct().collect()]

        for d in dates:
            df.filter(F.col("date") == d).write.option("header", True).option(
                "delimiter", sep
            ).mode("overwrite").csv(
                str(out_dir / f"daily_summary_{d.replace('-', '')}")
            )
