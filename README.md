# AI Nutrition

- `scripts/calorie_model_analysis_v2.py` your analysis script (exact copy).
- `scripts/train_calorie_model.py` production model training script using GBR.
- `app.py` Streamlit interface.

## Quick Start
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp env.example .env
# If using Ollama:
# ollama serve  (in separate terminal)
# ollama pull mistral

# (If you have a trained model) place models/calorie_regressor.pkl file.
# (Data) place data/nhanes_model_ready.csv and data/FOOD-DATA-GROUP1-5.csv files.

# To run the analysis script:
python scripts/calorie_model_analysis_v2.py

# Application:
streamlit run app.py 