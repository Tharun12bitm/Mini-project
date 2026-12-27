import os
from datetime import datetime, timezone
from typing import Literal, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

router = APIRouter(prefix="/pricing", tags=["Fair-Wage Pricing Engine"])

COMPLEXITY_MULTIPLIERS: dict[str, float] = {
    "simple": 1.0,
    "moderate": 1.18,
    "intricate": 1.38,
}

FAIR_WAGE_FLOOR_MARGIN = 0.25

CLUSTER_HOURLY_RATES: dict[str, float] = {
    "handloom_weaving": 95.0,
    "pottery_terracotta": 80.0,
    "bamboo_craft": 75.0,
    "wood_carving": 110.0,
    "brass_metalwork": 120.0,
    "block_printing": 90.0,
    "embroidery_zari": 105.0,
    "cane_jute": 72.0,
    "stone_carving": 130.0,
}

# Illustrative seed rows used only when MongoDB has no historical benchmark records yet.
SEED_BENCHMARKS = [
    {"craft_cluster": "handloom_weaving", "material_cost": 450, "labor_hours": 8, "complexity_factor": 1.18, "sale_price": 1950},
    {"craft_cluster": "handloom_weaving", "material_cost": 800, "labor_hours": 14, "complexity_factor": 1.38, "sale_price": 4100},
    {"craft_cluster": "pottery_terracotta", "material_cost": 120, "labor_hours": 4, "complexity_factor": 1.0, "sale_price": 620},
    {"craft_cluster": "pottery_terracotta", "material_cost": 220, "labor_hours": 6, "complexity_factor": 1.18, "sale_price": 1150},
    {"craft_cluster": "bamboo_craft", "material_cost": 150, "labor_hours": 5, "complexity_factor": 1.0, "sale_price": 740},
    {"craft_cluster": "wood_carving", "material_cost": 600, "labor_hours": 12, "complexity_factor": 1.38, "sale_price": 3700},
    {"craft_cluster": "brass_metalwork", "material_cost": 900, "labor_hours": 10, "complexity_factor": 1.38, "sale_price": 4050},
    {"craft_cluster": "block_printing", "material_cost": 300, "labor_hours": 6, "complexity_factor": 1.18, "sale_price": 1380},
    {"craft_cluster": "embroidery_zari", "material_cost": 550, "labor_hours": 11, "complexity_factor": 1.38, "sale_price": 3250},
    {"craft_cluster": "cane_jute", "material_cost": 140, "labor_hours": 4, "complexity_factor": 1.0, "sale_price": 600},
    {"craft_cluster": "stone_carving", "material_cost": 700, "labor_hours": 16, "complexity_factor": 1.38, "sale_price": 5100},
]


class PriceEvaluationRequest(BaseModel):
    craft_cluster: str
    material_cost: float = Field(ge=0)
    labor_hours: float = Field(gt=0)
    complexity: Literal["simple", "moderate", "intricate"] = "moderate"
    asking_price: Optional[float] = Field(default=None, ge=0)


def _get_mongo_db():
    uri = os.getenv("MONGO_URI", "mongodb://localhost:27017")
    db_name = os.getenv("MONGO_DB_NAME", "artisan_marketplace")
    client = MongoClient(uri, serverSelectionTimeoutMS=1500)
    client.admin.command("ping")
    return client[db_name]


def _load_benchmark_dataframe() -> tuple[pd.DataFrame, str]:
    try:
        db = _get_mongo_db()
        docs = list(db["price_benchmarks"].find({}, {"_id": 0}))
        if len(docs) >= 5:
            return pd.DataFrame(docs), "mongodb"
    except PyMongoError:
        pass
    return pd.DataFrame(SEED_BENCHMARKS), "seed_fallback"


def _build_benchmark_pipeline(df: pd.DataFrame) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("cluster", OneHotEncoder(handle_unknown="ignore"), ["craft_cluster"]),
            ("numeric", "passthrough", ["material_cost", "labor_hours", "complexity_factor"]),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=120, random_state=42)),
        ]
    )
    features = df[["craft_cluster", "material_cost", "labor_hours", "complexity_factor"]]
    target = df["sale_price"].to_numpy(dtype=np.float64)
    pipeline.fit(features, target)
    return pipeline


@router.post("/evaluate")
def evaluate_fair_price(payload: PriceEvaluationRequest):
    cluster_key = payload.craft_cluster.lower().strip()
    if cluster_key not in CLUSTER_HOURLY_RATES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown cluster '{payload.craft_cluster}'. Available: {list(CLUSTER_HOURLY_RATES.keys())}",
        )

    hourly_rate = CLUSTER_HOURLY_RATES[cluster_key]
    multiplier = COMPLEXITY_MULTIPLIERS[payload.complexity]

    raw_cost = payload.material_cost + (payload.labor_hours * hourly_rate)
    adjusted_cost = float(np.round(raw_cost * multiplier, 2))
    fair_wage_floor = float(np.round(adjusted_cost * (1.0 + FAIR_WAGE_FLOOR_MARGIN), 2))

    df, data_source = _load_benchmark_dataframe()
    model = _build_benchmark_pipeline(df)
    input_df = pd.DataFrame(
        [
            {
                "craft_cluster": cluster_key,
                "material_cost": payload.material_cost,
                "labor_hours": payload.labor_hours,
                "complexity_factor": multiplier,
            }
        ]
    )
    predicted = float(np.round(model.predict(input_df)[0], 2))
    recommended_price = max(fair_wage_floor, predicted)

    is_allowed = True
    status = "APPROVED"
    if payload.asking_price is not None and payload.asking_price < fair_wage_floor:
        is_allowed = False
        status = "BLOCKED_BELOW_FAIR_WAGE_FLOOR"

    record = {
        "craft_cluster": cluster_key,
        "material_cost": payload.material_cost,
        "labor_hours": payload.labor_hours,
        "complexity": payload.complexity,
        "complexity_multiplier": multiplier,
        "cluster_hourly_rate": hourly_rate,
        "adjusted_cost_inr": adjusted_cost,
        "fair_wage_floor_inr": fair_wage_floor,
        "benchmark_predicted_inr": predicted,
        "recommended_price_inr": recommended_price,
        "asking_price_inr": payload.asking_price,
        "allowed": is_allowed,
        "status": status,
        "benchmark_source": data_source,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }

    stored = False
    try:
        db = _get_mongo_db()
        db["pricing_evaluations"].insert_one({**record})
        stored = True
    except PyMongoError:
        stored = False

    record["stored_in_mongodb"] = stored
    return record