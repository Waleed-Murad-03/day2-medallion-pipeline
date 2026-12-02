import csv
import io
import os
from concurrent.futures import ThreadPoolExecutor

from azure.cosmos import CosmosClient, PartitionKey
from azure.storage.blob import BlobServiceClient

# --- Settings (read from the $env: notes, with backup values) ---
CONNECTION_STRING = os.getenv(
    "AZURE_STORAGE_CONNECTION_STRING",
    "DefaultEndpointsProtocol=http;"
    "AccountName=devstoreaccount1;"
    "AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;"
    "BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;",
)
COSMOS_ENDPOINT = os.getenv("COSMOS_ENDPOINT", "http://localhost:8081")
COSMOS_KEY = os.getenv(
    "COSMOS_KEY",
    "C2y6yDjf5/R+ob0N8A7Cgv30VRDJIWEHLM+4QDU5DE2nQ9nDuVTqobD4b8mGGyPMbIZnqyMsEcaGQy67XIw/Jw==",
)
COSMOS_DATABASE = os.getenv("COSMOS_DATABASE", "day2_lab")

LAKEHOUSE_CONTAINER = "lakehouse"
BLOB_NAME = "raw/demand_forecasting_data.csv"


# ---------------------------------------------------------------
# Step 1: Download the CSV from Blob Storage
# ---------------------------------------------------------------
def download_csv():
    blob_service = BlobServiceClient.from_connection_string(CONNECTION_STRING)
    blob = blob_service.get_blob_client(LAKEHOUSE_CONTAINER, BLOB_NAME)
    text = blob.download_blob().readall().decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(text)))
    print(f"Step 1: downloaded {len(rows)} rows from {LAKEHOUSE_CONTAINER}/{BLOB_NAME}")
    return rows


# ---------------------------------------------------------------
# Step 2: BRONZE = raw rows, unchanged (we only add an id)
# ---------------------------------------------------------------
def make_bronze(rows):
    bronze = []
    for number, row in enumerate(rows, start=1):
        item = dict(row)
        item["id"] = f"row-{number}"
        bronze.append(item)
    return bronze


# ---------------------------------------------------------------
# Step 3: SILVER = cleaned rows
# ---------------------------------------------------------------
def make_silver(bronze):
    silver = []
    for row in bronze:
        silver.append(
            {
                "id": row["id"],
                "date": row["Date"],
                "month": row["Date"][:7],
                "product_id": row["Product_ID"],
                "base_sales": int(row["Base_Sales"]),
                "marketing_campaign": row["Marketing_Campaign"] or "None",
                "marketing_effect": round(float(row["Marketing_Effect"]), 2),
                "season": row["Seasonal_Trend"],
                "seasonal_effect": float(row["Seasonal_Effect"]),
                "price": round(float(row["Price"]), 2),
                "discount": round(float(row["Discount"]), 2),
                "competitor_price": round(float(row["Competitor_Price"]), 2),
                "stock_availability": int(row["Stock_Availability"]),
                "public_holiday": row["Public_Holiday"] == "True",
                "demand": int(row["Demand"]),
            }
        )
    return silver


# ---------------------------------------------------------------
# Step 4: GOLD = summary per product per month
# ---------------------------------------------------------------
def make_gold(silver):
    groups = {}
    for row in silver:
        key = (row["product_id"], row["month"])
        if key not in groups:
            groups[key] = {"rows": 0, "demand": 0, "price": 0.0, "discount": 0.0}
        g = groups[key]
        g["rows"] += 1
        g["demand"] += row["demand"]
        g["price"] += row["price"]
        g["discount"] += row["discount"]

    gold = []
    for (product_id, month), g in sorted(groups.items()):
        gold.append(
            {
                "id": f"{product_id}-{month}",
                "product_id": product_id,
                "month": month,
                "records": g["rows"],
                "total_demand": g["demand"],
                "average_demand": round(g["demand"] / g["rows"], 2),
                "average_price": round(g["price"] / g["rows"], 2),
                "average_discount": round(g["discount"] / g["rows"], 3),
            }
        )
    return gold


# ---------------------------------------------------------------
# Step 5: Save everything into Cosmos DB
# ---------------------------------------------------------------
def save(database, container_name, partition_path, items):
    container = database.create_container_if_not_exists(
        id=container_name,
        partition_key=PartitionKey(path=partition_path),
    )
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(container.upsert_item, items))
    print(f"   saved {len(items)} items into '{container_name}'")


def main():
    rows = download_csv()

    bronze = make_bronze(rows)
    silver = make_silver(bronze)
    gold = make_gold(silver)
    print(f"Step 2-4: bronze={len(bronze)}, silver={len(silver)}, gold={len(gold)}")

    client = CosmosClient(
        COSMOS_ENDPOINT, credential=COSMOS_KEY, enable_endpoint_discovery=False
    )
    database = client.create_database_if_not_exists(id=COSMOS_DATABASE)

    print("Step 5: saving to Cosmos DB (this can take a few minutes)...")
    save(database, "bronze", "/Product_ID", bronze)
    save(database, "silver", "/product_id", silver)
    save(database, "gold", "/product_id", gold)

    print("Done! Bronze, silver and gold are in Cosmos DB.")


if __name__ == "__main__":
    main()
