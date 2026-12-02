"""Gold: daily totals per store, built from Silver (PROJECT_CONTEXT.md section 7)."""

import json

import pandas as pd


def make_gold(silver_items):
    """Return one item per date and store: total_sales, total_promotions, families_sold."""
    table = pd.DataFrame(silver_items)
    table["sold"] = table["sales"] > 0
    gold = table.groupby(["date", "store_nbr"], as_index=False).agg(
        total_sales=("sales", "sum"),
        total_promotions=("onpromotion", "sum"),
        families_sold=("sold", "sum"),
    )
    gold["total_sales"] = gold["total_sales"].round(2)
    gold.insert(0, "id", gold["date"] + "_" + gold["store_nbr"].astype(str))
    return json.loads(gold.to_json(orient="records"))
