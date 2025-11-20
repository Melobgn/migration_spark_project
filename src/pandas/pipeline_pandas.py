from __future__ import annotations

import sqlite3
from glob import glob
from pathlib import Path
from datetime import datetime

import pandas as pd
import yaml


class PipelineConfig:
    """Configuration commune aux pipelines Pandas & PySpark."""

    def __init__(self, cfg: dict):
        self.input_dir = Path(cfg.get("input_dir", "./data/march-input"))
        self.output_dir = Path(cfg.get("output_dir", "./data/out_pandas"))
        self.db_path = Path(cfg.get("db_path", "./data/sales_db_pandas.db"))
        self.csv_sep = cfg.get("csv_sep", ";")
        self.csv_encoding = cfg.get("csv_encoding", "utf-8")
        self.float_format = cfg.get("csv_float_format", "%.2f")

    @classmethod
    def from_yaml(cls, path: str) -> "PipelineConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(data)

    def ensure_outdir(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)


# ============================================
# Helpers métier
# ============================================


def controle_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if v is None:
        return False
    s = str(v).strip().lower()
    return s in ("1", "true", "yes", "y", "t")


def to_date(s):
    s = str(s)
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    raise ValueError(f"Format de date non reconnu: {s}")


# ============================================
# Pipeline Pandas
# ============================================


class PandasSalesPipeline:
    def __init__(self, cfg: PipelineConfig, verbose: bool = True):
        self.cfg = cfg
        self.verbose = verbose

        self.customers: pd.DataFrame | None = None
        self.refunds: pd.DataFrame | None = None
        self.orders: pd.DataFrame | None = None
        self.per_order: pd.DataFrame | None = None
        self.agg: pd.DataFrame | None = None

        self.cfg.ensure_outdir()

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    # -----------------------------
    # Pipeline complet
    # -----------------------------
    def run(self, save: bool = True) -> pd.DataFrame:
        self._load_inputs()
        self._transform_customers()
        self._transform_refunds()
        self._transform_orders()
        self._build_per_order()
        self._join_customers_and_refunds()
        self._aggregate_daily_city_sales()

        if save:
            self._save_outputs()

        return self.agg.copy()

    # -----------------------------
    # Steps
    # -----------------------------

    def _load_inputs(self) -> None:
        cfg = self.cfg

        self.customers = pd.read_csv(cfg.input_dir / "customers.csv")
        self.refunds = pd.read_csv(cfg.input_dir / "refunds.csv")

        pattern = str(cfg.input_dir / "orders_*.json")
        files = sorted(glob(pattern))
        dfs = [pd.read_json(f) for f in files]

        self.orders = pd.concat(dfs, ignore_index=True)

    def _transform_customers(self) -> None:
        assert self.customers is not None
        df = self.customers
        df["is_active"] = df["is_active"].apply(controle_bool)
        df = df.astype({"customer_id": "string", "city": "string"})
        self.customers = df

    def _transform_refunds(self) -> None:
        assert self.refunds is not None
        df = self.refunds
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
        df["created_at"] = df["created_at"].astype("string")
        self.refunds = df

    def _transform_orders(self) -> None:
        assert self.orders is not None
        df = self.orders

        df = df[df["payment_status"] == "paid"].copy()
        df = df.explode("items", ignore_index=True)

        items = pd.json_normalize(df["items"]).add_prefix("item_")
        df = pd.concat([df.drop(columns=["items"]), items], axis=1)

        neg_mask = df["item_unit_price"] < 0
        if neg_mask.sum() > 0:
            rejects_path = self.cfg.output_dir / "rejects_items_pandas.csv"
            df.loc[neg_mask].to_csv(rejects_path, index=False)

        df = df.loc[df["item_unit_price"] >= 0].copy()

        df = df.sort_values(["order_id", "created_at"]).drop_duplicates(
            "order_id", keep="first"
        )

        self.orders = df

    def _build_per_order(self) -> None:
        assert self.orders is not None
        df = self.orders.copy()
        df["line_gross"] = df["item_qty"] * df["item_unit_price"]

        per_order = df.groupby(
            ["order_id", "customer_id", "channel", "created_at"],
            as_index=False,
        ).agg(
            items_sold=("item_qty", "sum"),
            gross_revenue_eur=("line_gross", "sum"),
        )

        self.per_order = per_order

    def _join_customers_and_refunds(self) -> None:
        assert self.per_order is not None
        assert self.customers is not None
        assert self.refunds is not None

        df = self.per_order

        df = df.merge(
            self.customers[["customer_id", "city", "is_active"]],
            on="customer_id",
            how="left",
        )

        df = df[df["is_active"]].copy()

        df["order_date"] = df["created_at"].apply(to_date)

        refunds_sum = (
            self.refunds.groupby("order_id", as_index=False)["amount"]
            .sum()
            .rename(columns={"amount": "refunds_eur"})
        )

        df = df.merge(refunds_sum, on="order_id", how="left").fillna(
            {"refunds_eur": 0.0}
        )

        self.per_order = df

    def _aggregate_daily_city_sales(self) -> None:
        assert self.per_order is not None

        df = self.per_order

        agg = df.groupby(
            ["order_date", "city", "channel"],
            as_index=False,
        ).agg(
            orders_count=("order_id", "nunique"),
            unique_customers=("customer_id", "nunique"),
            items_sold=("items_sold", "sum"),
            gross_revenue_eur=("gross_revenue_eur", "sum"),
            refunds_eur=("refunds_eur", "sum"),
        )

        agg["net_revenue_eur"] = agg["gross_revenue_eur"] + agg["refunds_eur"]
        agg = agg.rename(columns={"order_date": "date"})
        agg = agg.sort_values(["date", "city", "channel"]).reset_index(drop=True)

        self.agg = agg

    def _save_outputs(self) -> None:
        assert self.agg is not None
        cfg = self.cfg
        df = self.agg

        conn = sqlite3.connect(cfg.db_path)
        df.to_sql("daily_city_sales", conn, if_exists="replace", index=False)
        conn.close()

        for d, sub in df.groupby("date"):
            out = cfg.output_dir / f"daily_summary_{d.replace('-', '')}.csv"
            sub.to_csv(
                out,
                index=False,
                sep=cfg.csv_sep,
                encoding=cfg.csv_encoding,
            )

        df.to_csv(
            cfg.output_dir / "daily_summary_all.csv",
            index=False,
            sep=cfg.csv_sep,
            encoding=cfg.csv_encoding,
        )


# ============================================
# MAIN pour exécution manuelle (robuste)
# ============================================

if __name__ == "__main__":
    # On se place par rapport à la racine du projet
    project_root = Path(__file__).resolve().parents[2]

    candidates = ["settings_pandas.yaml", "settings.yaml"]
    cfg_path: Path | None = None
    for name in candidates:
        p = project_root / name
        if p.exists():
            cfg_path = p
            break

    if cfg_path is None:
        raise FileNotFoundError(
            "Aucun fichier de configuration trouvé "
            "(settings_pandas.yaml ou settings.yaml)."
        )

    print(f"Utilisation du fichier de config : {cfg_path}")
    cfg = PipelineConfig.from_yaml(str(cfg_path))

    pipeline = PandasSalesPipeline(cfg, verbose=True)
    df_final = pipeline.run(save=True)
    print(df_final.head())
    print(f"Nb de lignes agrégées : {len(df_final)}")
