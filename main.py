import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

app = FastAPI(title="California House Price Prediction API")

# Allow the front-end (served from the same app, but also useful for local
# development where index.html might be opened separately) to call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("house_model.joblib")
features = joblib.load("house_features.joblib")


# input Schema Ready
class HouseFeatures(BaseModel):
    MedInc: float = Field(gt=0, description="Median income of neighbourhood (in $10,000s)")
    HouseAge: float = Field(gt=0, description="Average age of house in the block")
    AveRooms: float = Field(gt=0, description="Average number of rooms")
    AveBedrms: float = Field(gt=0, description="Average number of bedrooms")
    Population: float = Field(gt=0, description="Population of the block")
    AveOccup: float = Field(gt=0, description="Average number of household members")
    Latitude: float = Field(description="Latitude of the block")
    Longitude: float = Field(description="Longitude of the block")


@app.get("/api")
def home():
    return {
        "message": "California house prediction api",
        "status": "running",
        "endpoint": "send POST request to /predict",
    }


@app.get("/health")
def health():
    return {
        "status": "running",
        "model": "RandomForestRegressor",
        "features": features,
        "avg_error": "$39,000",
    }


# prediction
@app.post("/predict")
def predict(house: HouseFeatures):
    try:
        input_data = pd.DataFrame(
            [
                {
                    "MedInc": house.MedInc,
                    "HouseAge": house.HouseAge,
                    "AveRooms": house.AveRooms,
                    "AveBedrms": house.AveBedrms,
                    "Population": house.Population,
                    "AveOccup": house.AveOccup,
                    "Latitude": house.Latitude,
                    "Longitude": house.Longitude,
                }
            ]
        )

        # Keep the same feature order as training
        input_data = input_data[features]

        predicted = model.predict(input_data)[0]

        # California Housing dataset target is in $100,000 units
        price_usd = predicted * 100000

        return {
            "predicted_price": f"${price_usd:,.2f}",
            "predicted_price_raw": price_usd,
            "predicted_price_short": f"${predicted:.2f} hundred thousands",
            "confidence_range": f"${price_usd - 39000:,.0f} to ${price_usd + 39000:,.0f}",
            "confidence_low": price_usd - 39000,
            "confidence_high": price_usd + 39000,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"prediction failed: {str(e)}")


# Serve the front-end. Mounted last so it doesn't shadow the /predict,
# /health, /api routes above. "/" returns index.html, everything else
# under /static is served as-is (css/js/images if you split them out later).
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index():
    return FileResponse("static/index.html")
