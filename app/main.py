
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import pandas as pd
import joblib
import os

# 1. Create FastAPI application
app = FastAPI(
    title="Telecom Customer Churn Prediction API",
    description="ML-powered customer churn prediction and retention prioritization",
    version="1.0.0"
)

# 2. Load saved ML pipeline
MODEL_PATH = "models/telecom_churn_pipeline.joblib"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Trained model not found!")

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
threshold = saved_data["threshold"]


# 3. Define customer input structure
class CustomerInput(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


# 4. Define batch customer input structure
class BatchCustomerInput(BaseModel):
    customers: List[CustomerInput]


# 5. Define retention priority function
def assign_priority(probability):
    if probability >= 0.70:
        return "High"
    elif probability >= 0.40:
        return "Medium"
    return "Low"


# 6. Home endpoint
@app.get("/")
def home():
    return {
        "message": "Telecom Customer Churn Prediction API is running!"
    }


# 7. Health check endpoint
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


# 8. Single customer prediction
@app.post("/predict")
def predict_churn(customer: CustomerInput):

    try:
        customer_data = pd.DataFrame(
            [customer.model_dump()]
        )

        probability = float(
            model.predict_proba(customer_data)[0][1]
        )

        prediction = int(probability >= threshold)

        priority = assign_priority(probability)

        return {
            "churn_probability": round(probability, 4),
            "predicted_churn": prediction,
            "prediction_label": (
                "Likely to Churn"
                if prediction == 1
                else "Not Likely to Churn"
            ),
            "retention_priority": priority,
            "decision_threshold": threshold
        }

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


# 9. Batch customer prediction
@app.post("/batch-predict")
def batch_predict(batch: BatchCustomerInput):

    try:
        if not batch.customers:
            raise HTTPException(
                status_code=400,
                detail="Please provide at least one customer."
            )

        # Convert multiple customers into a DataFrame
        customer_data = pd.DataFrame([
            customer.model_dump()
            for customer in batch.customers
        ])

        # Predict churn probabilities
        probabilities = model.predict_proba(customer_data)[:, 1]

        results = []

        # Generate prediction for each customer
        for index, probability in enumerate(probabilities):

            prediction = int(probability >= threshold)

            priority = assign_priority(float(probability))

            results.append({
                "customer_number": index + 1,
                "churn_probability": round(float(probability), 4),
                "predicted_churn": prediction,
                "prediction_label": (
                    "Likely to Churn"
                    if prediction == 1
                    else "Not Likely to Churn"
                ),
                "retention_priority": priority
            })

        # Return batch summary and individual predictions
        return {
            "total_customers": len(results),

            "high_priority": sum(
                r["retention_priority"] == "High"
                for r in results
            ),

            "medium_priority": sum(
                r["retention_priority"] == "Medium"
                for r in results
            ),

            "low_priority": sum(
                r["retention_priority"] == "Low"
                for r in results
            ),

            "predictions": results
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
