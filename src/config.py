import os
from dotenv import load_dotenv
load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "mistral")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

DATA_NHANES = "data/nhanes_model_ready.csv"

MODEL_PATH = "models/calorie_regressor.pkl"
FIG_DIR = "figures" 