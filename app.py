from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import predict


st.set_page_config(
    page_title="ABSA Mini Project",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main-title {font-size: 2.1rem; font-weight: 700; color: #173b67; margin-bottom: .2rem;}
    .subtitle {color: #555; margin-bottom: 1.2rem;}
    .college-box {background: #eef4fb; border-left: 5px solid #245b94;
                  padding: .8rem 1rem; margin-bottom: 1.2rem;}
    .result-card {padding: 1rem 1.2rem; border-radius: 6px; margin: 1rem 0;
                  border: 1px solid #bbb;}
    .positive {background: rgba(34,197,94,.12);}
    .negative {background: rgba(239,68,68,.12);}
    .neutral {background: rgba(100,116,139,.12);}
    </style>
    """,
    unsafe_allow_html=True,
)


def find_checkpoints() -> list[Path]:
    preferred = [
        Path("outputs/attention/best_model.pt"),
        Path("outputs/verified_kaggle/attention/best_model.pt"),
        Path("outputs/lstm/best_model.pt"),
    ]
    discovered = list(Path("outputs").glob("**/best_model.pt"))
    unique = []
    for item in preferred + discovered:
        if item.exists() and item not in unique:
            unique.append(item)
    return unique


st.markdown('<div class="main-title">Aspect-Level Sentiment Analysis</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Third-Year Engineering Mini Project using BiLSTM and Attention Mechanism</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="college-box"><b>Student Name:</b> Your Name &nbsp; | &nbsp; '
    '<b>Project:</b> Aspect-Level Sentiment Analysis &nbsp; | &nbsp; <b>Dataset:</b> SemEval-2014</div>',
    unsafe_allow_html=True,
)

checkpoints = find_checkpoints()
if not checkpoints:
    st.error("No trained model was found. Train one with: python -m src.train --model attention --epochs 25")
    st.stop()

with st.sidebar:
    st.header("Project Details")
    st.write("**Domain:** Natural Language Processing")
    st.write("**Framework:** PyTorch")
    st.write("**Model:** BiLSTM + Attention")
    st.write("**Classes:** Positive, Neutral, Negative")
    st.divider()
    st.subheader("Select model")
    checkpoint = st.selectbox(
        "Checkpoint",
        checkpoints,
        format_func=lambda path: str(path).replace("\\", "/"),
    )
    st.caption("For the final demonstration, select the model trained for 20–25 epochs.")
    st.divider()
    st.markdown("**Sentiment classes**")
    st.markdown("🟢 Positive  \n🔴 Negative  \n⚪ Neutral")

tab_predict, tab_method, tab_dataset = st.tabs(["Sentiment Prediction", "Methodology", "Dataset Information"])

examples = {
    "Restaurant service": ("The food was excellent but the service was painfully slow.", "service"),
    "Restaurant food": ("The food was excellent but the service was painfully slow.", "food"),
    "Laptop battery": ("The screen is beautiful, although the battery barely lasts two hours.", "battery"),
    "Write my own": ("", ""),
}
with tab_predict:
    st.subheader("Enter Review Details")
    st.write("Enter a review sentence and specify which aspect you want to analyse.")
    choice = st.selectbox("Sample reviews", list(examples))
    example_text, example_aspect = examples[choice]

    left, right = st.columns([3, 1])
    with left:
        text = st.text_area(
            "Review sentence",
            value=example_text,
            height=120,
            placeholder="Example: The laptop is fast but its battery is disappointing.",
        )
    with right:
        aspect = st.text_input(
            "Aspect term",
            value=example_aspect,
            placeholder="Example: battery",
        )
        st.info("An aspect is the feature being discussed, such as food, service, screen or battery.")

    if st.button("Predict Sentiment", type="primary"):
        if not text.strip() or not aspect.strip():
            st.warning("Please enter both a review sentence and an aspect term.")
        elif aspect.lower() not in text.lower():
            st.warning("The aspect term must be present in the review sentence.")
        else:
            with st.spinner("Processing review..."):
                try:
                    result = predict(str(checkpoint), text, aspect)
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")
                    st.stop()

            sentiment = result["prediction"]
            icons = {"positive": "🟢", "negative": "🔴", "neutral": "⚪"}
            st.markdown(
                f'<div class="result-card {sentiment}"><b>{icons[sentiment]} Predicted Sentiment: '
                f'{sentiment.title()}</b><br>Selected Aspect: {aspect}</div>',
                unsafe_allow_html=True,
            )

            probabilities = pd.DataFrame(
                {"Sentiment": ["Negative", "Neutral", "Positive"],
                 "Probability": [result["negative"], result["neutral"], result["positive"]]}
            ).set_index("Sentiment")
            st.subheader("Class Probabilities")
            st.bar_chart(probabilities, horizontal=True, color="#245b94")
            st.dataframe(probabilities.style.format({"Probability": "{:.1%}"}), width="stretch")

            attention = result.get("top_attention_words")
            if attention:
                with st.expander("View attention weights"):
                    st.write("These words received the highest attention scores from the model.")
                    attention_df = pd.DataFrame(attention, columns=["Word", "Attention weight"])
                    st.dataframe(attention_df.style.format({"Attention weight": "{:.4f}"}),
                                 hide_index=True, width="stretch")

with tab_method:
    st.subheader("Project Methodology")
    st.markdown(
        """
        1. Collect Laptop and Restaurant reviews from SemEval-2014.
        2. Clean URLs, punctuation, emojis and special characters.
        3. Extract aspect terms and sentiment labels.
        4. Tokenize text and create train, validation and test sets.
        5. Train an LSTM baseline model.
        6. Train the proposed BiLSTM model with aspect attention.
        7. Evaluate using accuracy, macro-F1 and confusion matrix.
        """
    )
    st.code("Dataset → Preprocessing → Embedding → BiLSTM → Attention → Classification", language=None)
    st.subheader("Model Architecture")
    st.write("The attention layer uses the selected aspect to focus on the most relevant context words before sentiment classification.")

with tab_dataset:
    st.subheader("SemEval-2014 Dataset Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Samples", "5,845")
    c2.metric("Positive", "3,121")
    c3.metric("Negative", "1,637")
    c4.metric("Neutral", "1,087")
    st.write("The project combines the labelled Laptop and Restaurant aspect-term datasets.")
    st.write("**Data split:** 70% training, 15% validation and 15% testing.")
    chart_path = Path("outputs/eda/dataset_analysis.png")
    if chart_path.exists():
        st.image(str(chart_path), caption="Exploratory Data Analysis")

st.divider()
st.caption("Engineering Mini Project | Python, PyTorch and Streamlit | Replace 'Your Name' above before submission")
