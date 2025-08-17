import streamlit as st
from src.config import MODEL_PATH
from src.predictor import load_model, build_feature_row
from src.llm_parser import parse_prefs
from src.llm_recommender import get_llm_recommendations

st.set_page_config(page_title="AI Nutrition Recommendation System", page_icon="🥗", layout="centered")

@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)

st.title("🥗 Personalized Nutrition Recommendation System")

with st.form("inputs"):
    col1, col2 = st.columns(2)
    age = col1.number_input("Age", min_value=10, max_value=100, value=28)
    height = col2.number_input("Height (cm)", min_value=120, max_value=220, value=165)
    weight = col1.number_input("Weight (kg)", min_value=35, max_value=200, value=58)
    gender = col2.selectbox("Gender (optional)", ["", "Male", "Female"])
    prefs_text = st.text_input("Diet Preferences (e.g., 'vegan, low-carb, gluten-free')")
    submitted = st.form_submit_button("Calculate")

if submitted:
    try:
        model = get_model()
        row = build_feature_row(age, height, weight, gender or None)
        target_cal = float(model.predict(row)[0])
        st.success(f"🧮 Estimated daily energy target: **{int(target_cal)} kcal**")

        # Display nutrition information
        st.subheader("📊 Nutrition Information")
        col1, col2, col3 = st.columns(3)
        
        protein_cal = target_cal * 0.25  # 25% protein
        carb_cal = target_cal * 0.45     # 45% carbs
        fat_cal = target_cal * 0.30      # 30% fat
        
        col1.metric("Protein", f"{int(protein_cal/4)}g", f"{int(protein_cal)} kcal")
        col2.metric("Carbohydrates", f"{int(carb_cal/4)}g", f"{int(carb_cal)} kcal")
        col3.metric("Fat", f"{int(fat_cal/9)}g", f"{int(fat_cal)} kcal")

        # LLM recommendations (optional)
        if prefs_text:
            st.success("✅ Calorie calculation completed! Preparing your personalized meal plan...")
            
            try:
                prefs = parse_prefs(prefs_text)
                st.caption(f"LLM interpreted preferences: {prefs if prefs else '—'}")
                
                st.subheader("📋 Your Personalized Meal Plan")
                with st.spinner("🤖 AI is creating your meal plan..."):
                    recommendations = get_llm_recommendations(target_cal, prefs_text)
                    st.write(recommendations)
            except Exception as e:
                st.warning("⚠️ LLM recommendations are not available. To enable AI food recommendations, please start Ollama server.")
                st.info("💡 You can still use the calorie and nutrition information above.")
        
        st.info("💡 This is an AI-powered estimate. For personalized nutrition advice, consult with a healthcare professional.")
        
    except Exception as e:
        st.error(f"Error: {e}\nPlease make sure the model is trained and data files are available.") 