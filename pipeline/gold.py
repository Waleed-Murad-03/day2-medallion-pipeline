"""Gold: daily totals per store built from Silver, plus the model's results.

Every gold item has a record_type:
  daily_store_totals    one per date and store (PROJECT_CONTEXT.md section 5.3)
  model_family_metrics  one per model run, split (validation/test) and family
  model_summary         one per model run: overall scores, baselines, best settings
  validation_prediction one per validation row: actual vs predicted sales
Model metric items use store_nbr "model" as their partition key value; validation
predictions use their real store_nbr, so GET /gold/{store_nbr} returns them too.
"""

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
    gold.insert(1, "record_type", "daily_store_totals")
    return json.loads(gold.to_json(orient="records"))


def make_model_gold(metrics, model_version):
    """Return gold items for one trained model: per-family accuracy and an overall summary."""
    items = []
    for split in ("validation", "test"):
        for family, scores in metrics[f"{split}_by_family"].items():
            items.append(
                {
                    "id": f"{model_version}_{split}_{family.replace('/', '-').replace(' ', '_')}",
                    "record_type": "model_family_metrics",
                    "store_nbr": "model",
                    "model_version": model_version,
                    "split": split,
                    "family": family,
                    "start": metrics["split_dates"][split]["start"],
                    "end": metrics["split_dates"][split]["end"],
                    **scores,
                }
            )
    for row in metrics.get("validation_predictions", []):
        family_id = row["family"].replace("/", "-").replace(" ", "_")
        items.append(
            {
                "id": f"{model_version}_val_{row['date']}_{row['store_nbr']}_{family_id}",
                "record_type": "validation_prediction",
                "model_version": model_version,
                **row,
                "error": round(row["predicted"] - row["actual"], 2),
            }
        )
    items.append(
        {
            "id": f"{model_version}_summary",
            "record_type": "model_summary",
            "store_nbr": "model",
            "model_version": model_version,
            "split_dates": metrics["split_dates"],
            "best_params": metrics["best_params"],
            "best_iteration": metrics["best_iteration"],
            "validation_scores": metrics["scores"]["validation"],
            "test_scores": metrics["scores"]["test"],
            "test_beats_seasonal_naive": metrics["test_beats_seasonal_naive"],
        }
    )
    return items
