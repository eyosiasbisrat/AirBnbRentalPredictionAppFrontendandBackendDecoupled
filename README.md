# Airbnb Rental Price Prediction - Model Deployment

A containerized, decoupled web application that deploys an XGBoost rental price prediction model using Flask backend and Streamlit frontend.

## Overview

This project addresses Airbnb's need for scalable, real-time rental price predictions. The solution decouples the prediction API (Flask backend) from the user interface (Streamlit frontend), enabling independent scaling, maintenance, and deployment to cloud platforms like Hugging Face Spaces.

### Key Features

- **Real-Time Predictions**: Instant rental price forecasts for individual properties
- **Batch Predictions**: Process multiple properties via CSV upload
- **Containerized Deployment**: Docker-based setup for consistent environments
- **Decoupled Architecture**: Independent frontend and backend enabling flexible deployment
- **Pre-trained Model**: Leverages XGBoost model trained on historical rental data

## Project Structure

```
MLS2/
├── main.py                                          # Main entry point (if applicable)
├── pyproject.toml                                   # Python project dependencies
├── README.md                                        # This file
├── airbnb_rental_batch_data.csv                     # Sample batch prediction dataset
├── MLS2_Rental_Property_Price_Prediction_Frontend_BackendNotebook.ipynb
│                                                    # Jupyter notebook with full workflow
├── backend_files/                                   # Flask backend application
│   ├── app.py                                       # Flask API with /v1/rental and /v1/rentalbatch endpoints
│   ├── requirements.txt                             # Backend dependencies
│   ├── Dockerfile                                   # Docker container config for backend
│   └── rental_price_prediction_model_v1_0.joblib    # Serialized XGBoost model
└── frontend_files/                                  # Streamlit frontend application
    ├── app.py                                       # Streamlit UI for predictions
    ├── requirements.txt                             # Frontend dependencies
    └── Dockerfile                                   # Docker container config for frontend
```

## Dependencies

### Python Version
- **Python**: >= 3.12

### Core Libraries
- **pandas** == 2.2.2 - Data manipulation
- **numpy** == 2.0.2 - Numerical computations
- **scikit-learn** == 1.6.1 - ML utilities (preprocessing, scaling)
- **xgboost** == 2.1.4 - Gradient boosting model
- **joblib** == 1.4.2 - Model serialization/deserialization

### API & UI
- **flask** == 2.2.2 - REST API framework (backend)
- **streamlit** == 1.43.2 - Interactive UI framework (frontend)
- **requests** == 2.28.1 - HTTP client for frontend ↔ backend communication

### Deployment
- **huggingface-hub** == 0.29.3 - Hugging Face Spaces integration
- **gunicorn** == 20.1.0 - WSGI server for production

## Installation

### 1. Clone or Navigate to Project
```bash
cd "c:\Users\eyosi\AI_ML_CERTIFICATION\Model Deployment\MLS2"
```

### 2. Set Up Virtual Environment (Optional but Recommended)
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate
```

### 3. Install Dependencies
Using `uv` (recommended for speed):
```bash
uv sync
```

Or with pip:
```bash
pip install -r backend_files/requirements.txt
pip install -r frontend_files/requirements.txt
```

## Usage

### Option 1: Jupyter Notebook (Development)
Run the complete workflow in the notebook:
```bash
jupyter notebook MLS2_Rental_Property_Price_Prediction_Frontend_BackendNotebook.ipynb
```

The notebook includes:
- Model loading and verification
- Backend Flask app setup
- Frontend Streamlit app setup
- API endpoint testing (online and batch inference)
- Hugging Face Space deployment instructions

### Option 2: Run Backend Locally
```bash
cd backend_files
python app.py
```
Backend will be available at `http://localhost:5000`

**Endpoints:**
- `GET /` - Welcome message
- `POST /v1/rental` - Single property prediction (JSON input)
- `POST /v1/rentalbatch` - Batch predictions (CSV file upload)

### Option 3: Run Frontend Locally
```bash
cd frontend_files
streamlit run app.py
```
Frontend will open at `http://localhost:8501`

## Model Input Features

The trained XGBoost model expects the following features:

### Numerical Features
- `accommodates` - Number of guests
- `bathrooms` - Number of bathrooms
- `review_scores_rating` - Guest review rating (0-100)
- `bedrooms` - Number of bedrooms
- `beds` - Number of beds

### Categorical Features
- `room_type` - ["Entire home/apt", "Private room", "Shared room"]
- `cancellation_policy` - ["strict", "flexible", "moderate"]
- `cleaning_fee` - ["True", "False"]
- `instant_bookable` - ["t", "f"] or ["True", "False"]

## API Examples

### Single Property Prediction (Online)
```bash
curl -X POST http://localhost:5000/v1/rental \
  -H "Content-Type: application/json" \
  -d '{
    "room_type": "Entire home/apt",
    "accommodates": 5,
    "bathrooms": 3,
    "cancellation_policy": "strict",
    "cleaning_fee": true,
    "instant_bookable": "f",
    "review_scores_rating": 90,
    "bedrooms": 3,
    "beds": 3
  }'
```

**Response:**
```json
{"Predicted Price (in dollars)": 245.67}
```

### Batch Predictions
```bash
curl -X POST http://localhost:5000/v1/rentalbatch \
  -F "file=@airbnb_rental_batch_data.csv"
```

**Response:**
```json
{
  "property_id_1": 245.67,
  "property_id_2": 189.50,
  "property_id_3": 325.00
}
```

## Docker Deployment

### Build Backend Docker Image
```bash
cd backend_files
docker build -t airbnb-rental-backend:v1.0 .
docker run -p 7860:7860 airbnb-rental-backend:v1.0
```

### Build Frontend Docker Image
```bash
cd frontend_files
docker build -t airbnb-rental-frontend:v1.0 .
docker run -p 8501:8501 airbnb-rental-frontend:v1.0
```

## Deployment to Hugging Face Spaces

### Prerequisites
- Hugging Face account with API token
- Docker Space created on Hugging Face

### Backend Deployment
1. Create a Docker Space on Hugging Face
2. Upload files from `backend_files/` folder
3. Hugging Face will automatically build and deploy the Docker image
4. Access API at: `https://<username>-<space-name>.hf.space`

### Frontend Deployment
1. Create a separate Docker Space for the frontend
2. Upload files from `frontend_files/` folder
3. Update `frontend_files/app.py` with backend URL
4. Hugging Face will deploy the Streamlit app
5. Access UI at: `https://<username>-<frontend-space>.hf.space`

## Model Details

- **Algorithm**: XGBoost (Gradient Boosting)
- **Target Variable**: Log-transformed rental price
- **Model File**: `backend_files/rental_price_prediction_model_v1_0.joblib`
- **Preprocessing**: Handles imputation, scaling, and categorical encoding
- **Output**: Actual rental price in dollars (exponential transformation applied)

## Testing

### Run Sample Predictions
```python
import pandas as pd
import numpy as np
import joblib

# Load model
model = joblib.load("backend_files/rental_price_prediction_model_v1_0.joblib")

# Load batch data
data = pd.read_csv("airbnb_rental_batch_data.csv")

# Make predictions (returns log prices)
log_prices = model.predict(data)

# Convert to actual prices
actual_prices = np.exp(log_prices)

print(actual_prices)
```

## Troubleshooting

### ModuleNotFoundError: No module named 'joblib'
```bash
pip install joblib==1.4.2
```

### Streamlit Connection Error to Backend
- Verify backend URL in `frontend_files/app.py` matches deployed backend
- Ensure CORS is enabled or API is publicly accessible
- Check Hugging Face Space settings for public access

### Python Version Mismatch
The project requires Python >= 3.12. Check your version:
```bash
python --version
```

## Architecture

```
┌─────────────────────┐
│   Streamlit UI      │  (frontend)
│  (User Interface)   │
└──────────┬──────────┘
           │ HTTP Requests
           │ (JSON & CSV)
           ▼
┌─────────────────────┐
│  Flask REST API     │  (backend)
│  (/v1/rental,       │
│   /v1/rentalbatch)  │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  XGBoost Model      │  (joblib)
│  (Predictions)      │
└─────────────────────┘
```

## Project Team & Credits

- **Institution**: McCombs School of Business (UT Austin)
- **Program**: AI & Machine Learning Certification
- **Course**: Model Deployment: Week 2 - Containerization
- **Partner**: Great Learning

## License

This project is part of an educational certification program. Please refer to course guidelines for usage and distribution policies.

## Next Steps

1. ✅ Load and test the pre-trained model
2. ✅ Deploy backend to Hugging Face Spaces
3. ✅ Deploy frontend to Hugging Face Spaces
4. 📊 Monitor API usage and model performance
5. 🔄 Retrain model with new data (future iterations)
6. 📈 Implement A/B testing for pricing strategies

## Support & Questions

For issues or questions:
1. Check the Jupyter notebook for detailed step-by-step instructions
2. Review error messages and troubleshooting section above
3. Verify all dependencies are correctly installed
4. Ensure backend and frontend URLs are correctly configured

---

**Last Updated**: February 2026  
**Model Version**: v1.0  
**Deployment Status**: Ready for Hugging Face Spaces
