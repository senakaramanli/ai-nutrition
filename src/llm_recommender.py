import requests
from .config import OLLAMA_BASE_URL, LLM_MODEL

def get_llm_recommendations(target_calories: float, preferences: str) -> str:
    """Get personalized food recommendations from LLM based on calorie target and preferences."""
    
    system_prompt = f"""You are a professional dietitian. Create a detailed daily meal plan for {int(target_calories)} calories.

User preferences: {preferences}

Create a professional meal plan with exact portions and measurements. Format exactly like this:

🍳 BREAKFAST (~400 calories)
• 1 egg
• 1 slice whole wheat bread
• 1/2 cup yogurt
• 1 medium apple
• 1 cup coffee

🍽️ LUNCH (~500 calories)
• 1 chicken breast (100g)
• 1/2 cup brown rice
• 1 cup mixed vegetables
• 1 tbsp olive oil
• 1 medium orange

🍴 DINNER (~500 calories)
• 1 salmon fillet (120g)
• 1/2 cup quinoa
• 1 cup steamed broccoli
• 1 tbsp lemon juice
• 1 small banana

🍎 SNACK (~200 calories)
• 1/4 cup almonds
• 1 cup green tea

Use specific measurements and list each item on a separate line. Make it look exactly like a real dietitian's meal plan with clear portions."""

    payload = {
        "model": LLM_MODEL,
        "prompt": system_prompt,
        "stream": False
    }
    
    try:
        r = requests.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=30)
        r.raise_for_status()
        response = r.json().get("response", "Unable to generate recommendations at this time.")
        return response
    except Exception as e:
        return f"Error generating recommendations: {str(e)}. Please try again later." 