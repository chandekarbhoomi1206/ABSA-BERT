from __future__ import annotations

import json
import importlib
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import src.predict as prediction_module
from src.preprocessing import load_csv
from src.preprocessing import tokenize

# Streamlit reruns app.py when it changes but can retain already imported
# project modules. Reload prediction code so checkpoint-format fixes take
# effect immediately during local development.
prediction_module = importlib.reload(prediction_module)
predict = prediction_module.predict

st.set_page_config(page_title="ABSA • BERT", page_icon="✨", layout="wide", initial_sidebar_state="expanded")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed" / "semeval2014_absa.csv"
OUTPUTS = ROOT / "outputs"
LABELS = ["negative", "neutral", "positive"]

st.markdown("""<style>
.stApp{background:radial-gradient(circle at 75% 0,#2b230c,#0a0906 45%);color:#fff4cf}.block-container{max-width:1160px;padding-top:1.5rem}[data-testid='stSidebar']{background:#090906;border-right:1px solid #695100}[data-testid='stSidebar'] *{color:#fff4cf!important}h1,h2,h3{color:#f7d665!important}.hero{padding:2rem 2.2rem;margin-bottom:1rem;border:1px solid #8c6c00;border-radius:0 0 28px 28px;background:linear-gradient(110deg,#1b1608,#0b0b09)}.hero h1{font-size:3.1rem!important;margin:0;text-shadow:0 0 22px #9f7d1e}.hero p{font-size:1.15rem;color:#f5d983}.pill{display:inline-block;border:1px solid #8d6c00;border-radius:999px;padding:.35rem .8rem;margin-right:.4rem;font-weight:700;color:#f6d365}.card{background:#12120f;border:1px solid #927100;border-radius:16px;padding:1rem;min-height:78px}.card small{color:#e1c65f;font-weight:700}.card b{display:block;color:#fff0bd;font-size:1.22rem;margin-top:.35rem}.stTabs [data-baseweb='tab-list']{gap:1.4rem;border-bottom:1px solid #4c4634}.stTabs [data-baseweb='tab']{color:#fff4cf;padding:.7rem .1rem}.stTabs [aria-selected='true']{color:#f7d665!important;border-bottom-color:#ff4f5b!important}.stButton button{background:#f6d365!important;border:0!important;border-radius:999px!important;color:#221906!important;font-weight:800!important}.pipeline span{display:inline-block;border:1px solid #987700;border-radius:999px;padding:.45rem .7rem;margin:.2rem;color:#f7dc7e}.pipeline i{color:#e4ba1e;font-style:normal;font-size:1.2rem}
.result-panel{background:linear-gradient(120deg,#3a1d06,#16120d);border:1px solid #a87a05;border-radius:16px;padding:1.1rem 1.2rem;margin:1rem 0}.result-panel h3{margin:0 0 .8rem!important}.result-row{display:flex;justify-content:space-between;border-bottom:1px solid #62420d;padding:.55rem 0;color:#e8ca72;font-weight:650}.result-row:last-child{border:0}.result-row b{color:#fff7dc}.prob-card{text-align:center;background:linear-gradient(135deg,#2e1907,#14130f);border:1px solid #977200;border-radius:16px;padding:1.1rem .5rem}.prob-card b{display:block;color:#f7d665;font-size:1.05rem}.prob-card span{font-size:2rem;font-weight:800;color:#fff3ca}
.architecture{display:flex;align-items:center;gap:.35rem;flex-wrap:wrap;margin:1.3rem 0;padding:1rem;background:#0a0a08;border:1px solid #594600;border-radius:14px}.architecture .node{min-width:128px;flex:1;border:1px solid #a17c00;border-radius:12px;padding:.8rem .55rem;text-align:center;color:#f8dc7a;font-size:.82rem;font-weight:700}.architecture .node small{display:block;color:#fff4cf;font-weight:500;margin-top:.3rem}.architecture .arrow{font-size:1.5rem;color:#e6ba20}
</style>""", unsafe_allow_html=True)


def cards(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        with col:
            st.markdown(f"<div class='card'><small>{label}</small><b>{value}</b></div>", unsafe_allow_html=True)


def get_data():
    try: return load_csv(DATA) if DATA.exists() else None
    except (OSError, ValueError): return None


def get_models():
    if not OUTPUTS.exists(): return []
    first = [OUTPUTS / "bert" / "best_model.pt", OUTPUTS / "attention" / "best_model.pt", OUTPUTS / "bilstm" / "best_model.pt", OUTPUTS / "lstm" / "best_model.pt"]
    return list(dict.fromkeys(x for x in first + list(OUTPUTS.glob("**/best_model.pt")) if x.exists()))


def dataset_figure(frame: pd.DataFrame):
    """Create the SemEval distribution chart shown on the dataset tab."""
    view = frame.copy()
    view["text_length"] = view.text.map(lambda text: len(tokenize(text)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor="white")
    order = ["negative", "neutral", "positive"]
    counts = view.sentiment.value_counts().reindex(order, fill_value=0)
    axes[0].bar(counts.index, counts.values, color=["#3d7eab", "#f0a24a", "#3d9943"])
    axes[0].set_title("Sentiment Class Distribution")
    axes[0].set_xlabel("sentiment")
    axes[0].set_ylabel("count")
    labels = ["neutral", "positive", "negative"]
    colors = ["#3d7eab", "#f0a24a", "#3d9943"]
    axes[1].hist(
        [view.loc[view.sentiment == label, "text_length"] for label in labels],
        bins=24, stacked=True, label=labels, color=colors, alpha=.85,
    )
    axes[1].set_title("Sentence Length Distribution")
    axes[1].set_xlabel("text_length")
    axes[1].set_ylabel("Count")
    axes[1].legend(title="sentiment")
    fig.tight_layout()
    return fig


with st.sidebar:
    st.markdown("## Project Details")
    st.markdown("**Domain:** Natural Language Processing  \n**Framework:** PyTorch + Transformers  \n**Active Model:** BERT (aspect-aware)  \n**Classes:** Positive, Neutral, Negative")
    st.divider()
    st.markdown("**Sentiment classes**  \n🟢 Positive  \n🔴 Negative  \n⚪ Neutral")
    st.divider()
    st.caption("Fine-tuned bert-base-uncased")

st.markdown("""<div class='hero'><h1>Aspect-Level Sentiment Analysis</h1><p>Aspect-based sentiment prediction using a fine-tuned BERT model</p><span class='pill'>SemEval-2014 Dataset</span><span class='pill'>Main model: BERT</span></div>""", unsafe_allow_html=True)
data, models = get_data(), get_models()
predict_tab, method_tab, results_tab, data_tab = st.tabs(["Sentiment Prediction", "Methodology", "Results", "Dataset Information"])

with predict_tab:
    st.header("Enter Review Details")
    st.write("Enter a review sentence and specify which aspect you want to analyse.")
    bert_checkpoint = next((path for path in models if path.parent.name == "bert"), None)
    if bert_checkpoint is None:
        st.warning("No trained BERT checkpoint found. Train BERT manually using the command in the Methodology tab.")
    else:
        st.caption("Active model: BERT (aspect-aware)")
        examples = {"Restaurant service":("The food was excellent but the service was painfully slow.","service"), "Restaurant food":("The food was excellent but the service was painfully slow.","food"), "Laptop battery":("The screen is beautiful, although the battery barely lasts two hours.","battery"), "Write my own":("","")}
        pick = st.selectbox("Select sample review", examples)
        c1,c2=st.columns([3,1])
        with c1: text=st.text_area("Review sentence",value=examples[pick][0],height=120)
        with c2:
            aspect=st.text_input("Target Aspect",value=examples[pick][1])
            st.info("An aspect is the feature being discussed, such as food, service, screen or battery.")
        if st.button("Predict Sentiment"):
            if not text.strip() or not aspect.strip(): st.warning("Enter a review and a target aspect.")
            elif aspect.lower() not in text.lower(): st.warning("The aspect must appear in the review sentence.")
            else:
                try:
                    with st.spinner("BERT is analysing the review..."):
                        result=predict(str(bert_checkpoint),text,aspect)
                except Exception as error:
                    st.error(f"Prediction could not run: {error}")
                    st.stop()
                sentiment=result["prediction"].title(); confidence=result["confidence"]
                icon={"positive":"🟢","negative":"🔴","neutral":"⚪"}[result["prediction"]]
                st.markdown(f"""<div class='result-panel'><h3>Prediction Result</h3>
                <div class='result-row'><span>Sentiment</span><b>{icon} {sentiment}</b></div>
                <div class='result-row'><span>Target Aspect</span><b>{aspect.title()}</b></div>
                <div class='result-row'><span>Prediction Confidence</span><b>{confidence:.2%}</b></div>
                <div class='result-row'><span>Inference Time (ms)</span><b>{result['inference_ms']:,.1f} ms</b></div></div>""",unsafe_allow_html=True)
                st.write("Prediction Confidence")
                st.progress(confidence)
                st.subheader("Class Probabilities")
                for col,label in zip(st.columns(3),["negative","positive","neutral"]):
                    with col: st.markdown(f"<div class='prob-card'><b>{label.title()}</b><span>{result[label]:.2%}</span></div>",unsafe_allow_html=True)
                if result.get("top_attention_words"):
                    st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)
                    with st.expander("Word Attention Analysis",expanded=True):
                        attention=pd.DataFrame(result["top_attention_words"],columns=["Token","Weight"]).iloc[::-1]
                        fig,ax=plt.subplots(figsize=(8,4.4),facecolor="#090906");ax.set_facecolor("#11110f")
                        values=attention.Weight*100
                        ax.barh([f"#{len(attention)-i}  {word}" for i,word in enumerate(attention.Token)],values,color="#d9b535",edgecolor="#f5d76b")
                        ax.set_xlim(0,max(100,values.max()*1.2));ax.set_xlabel("Attention Weight (%)",color="#fff4cf");ax.tick_params(colors="#fff4cf")
                        for i,value in enumerate(values): ax.text(value+.5,i,f"{value:.3f}%",va="center",color="#fff4cf",fontweight="bold")
                        for spine in ax.spines.values(): spine.set_color("#977400")
                        fig.tight_layout();st.pyplot(fig,clear_figure=True)
                        st.caption("BERT final-layer attention is displayed for inspection; it is not a causal explanation.")

with method_tab:
    st.header("Methodology and Architecture")
    st.write("The system trains on labelled Laptop and Restaurant reviews from SemEval-2014. Each record keeps the review sentence, its target aspect, and one sentiment label. Text is cleaned conservatively, then BERT receives the review and aspect together as a paired input. The classification head predicts Negative, Neutral, or Positive for that specific aspect.")
    st.markdown("""<div class='architecture'>
      <div class='node'>SemEval-2014 Dataset<small>Review, aspect, label</small></div><div class='arrow'>→</div>
      <div class='node'>Text Preprocessing<small>Clean and tokenize</small></div><div class='arrow'>→</div>
      <div class='node'>Review [SEP] Aspect<small>Aspect-aware input pair</small></div><div class='arrow'>→</div>
      <div class='node'>Fine-tuned BERT<small>bert-base-uncased encoder</small></div><div class='arrow'>→</div>
      <div class='node'>Classification Head<small>Three-class softmax</small></div><div class='arrow'>→</div>
      <div class='node'>Sentiment Output<small>Positive / Neutral / Negative</small></div>
    </div>""",unsafe_allow_html=True)
    st.info("Aspect awareness lets the same review be positive for food and negative for service.")
    st.subheader("Manual training commands")
    st.code("py -m pip install transformers\npy scripts/prepare_data.py --kaggle-dir data/raw\npy -m src.train --model bert --epochs 5 --batch-size 16 --learning-rate 2e-5\npy -m src.train --model lstm --epochs 25 --batch-size 32\npy -m src.train --model bilstm --epochs 25 --batch-size 32\npy -m src.train --model attention --epochs 25 --batch-size 32",language="powershell")

with results_tab:
    st.header("Model Results")
    summaries=[]; reports=[]
    for file in (OUTPUTS.glob("**/metrics.json") if OUTPUTS.exists() else []):
        try:
            item=json.loads(file.read_text(encoding="utf-8")); name=item.get("model",file.parent.name)
            pretty={"bert":"BERT (Primary)","lstm":"LSTM","bilstm":"BiLSTM","attention":"BiLSTM + Attention"}.get(name,name.title())
            summaries.append({"Model":pretty,"Accuracy":item["test_accuracy"],"Macro-F1":item["test_macro_f1"],"Test Samples":item.get("test_samples","—")});reports.append((pretty,item,file.parent/"confusion_matrix.png"))
        except (OSError,ValueError,KeyError,json.JSONDecodeError): pass
    if not summaries: st.info("Metrics, learning history and confusion matrices appear here when manual training has finished.")
    else:
        main=next((x for x in summaries if "BERT" in x["Model"]),summaries[0]);cards([("Test Accuracy",f"{main['Accuracy']:.2%}"),("Macro-F1 Score",f"{main['Macro-F1']:.2%}"),("Test Samples",str(main['Test Samples']))])
        st.subheader("Training Configuration")
        cards([("Main Model","BERT (aspect-aware)"),("Input Format","Review [SEP] Aspect"),("Compared Models","LSTM, BiLSTM, BiLSTM + Attention"),("Dataset Split","70% / 15% / 15%")])
        st.write("")
        cards([("Maximum Sequence Length","128"),("Batch Size","16"),("Learning Rate","2e-5"),("Optimizer","AdamW")])
        st.subheader("Model Comparison (Highest to Lowest Accuracy)")
        table = pd.DataFrame(summaries).sort_values("Accuracy", ascending=False, kind="stable").reset_index(drop=True)
        table.insert(0, "Rank", table.index + 1)
        table["Accuracy"] = table["Accuracy"].map(lambda x: f"{x:.2%}")
        table["Macro-F1"] = table["Macro-F1"].map(lambda x: f"{x:.2%}")
        st.dataframe(table, hide_index=True, use_container_width=True)
        name,report,cm=next((entry for entry in reports if entry[1].get("model") == "bert"),reports[0]);st.subheader(f"Classification Report — {name}");report_table=pd.DataFrame(report["classification_report"]).T.reset_index(names="Class");report_table=report_table[report_table["Class"].isin(["negative","neutral","positive"])];st.dataframe(report_table,hide_index=True,use_container_width=True)
        history_path = next((path.parent / "history.csv" for _, _, path in reports if path.parent.name == "bert" and (path.parent / "history.csv").exists()), None)
        if history_path is None:
            history_path = next((path.parent / "history.csv" for _, _, path in reports if (path.parent / "history.csv").exists()), None)
        if history_path is not None:
            history = pd.read_csv(history_path)
            st.subheader("Learning Curves")
            curve = st.radio("Learning curve type", ["Accuracy", "Loss"], horizontal=True, label_visibility="collapsed", key="learning_curve")
            train_column, validation_column = ("train_accuracy", "val_accuracy") if curve == "Accuracy" else ("train_loss", "val_loss")
            fig, ax = plt.subplots(figsize=(9, 4.5), facecolor="#090906")
            ax.set_facecolor("#11110f")
            ax.plot(history["epoch"], history[train_column], marker="o", color="#d9b535", linewidth=2.4, label=f"Training {curve}")
            ax.plot(history["epoch"], history[validation_column], marker="o", color="#fff1a4", linewidth=2.4, label=f"Validation {curve}")
            ax.set_xlabel("Epochs", color="#fff4cf")
            ax.set_ylabel(curve, color="#fff4cf")
            if curve == "Accuracy": ax.set_ylim(0, 1)
            ax.tick_params(colors="#fff4cf")
            ax.grid(axis="y", color="#725b12", alpha=.42, linestyle="--")
            for spine in ax.spines.values(): spine.set_color("#977400")
            legend = ax.legend(facecolor="#11110f", edgecolor="#977400")
            for label in legend.get_texts(): label.set_color("#fff4cf")
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)
        if cm.exists(): st.image(str(cm),caption=f"Confusion Matrix for {name}")

with data_tab:
    st.header("SemEval-2014 Dataset Summary")
    if data is None: st.info("Prepare the Kaggle SemEval XML files first. The summary will update automatically.")
    else:
        cards([("Total Samples",f"{len(data):,}"),("Positive",f"{(data.sentiment=='positive').sum():,}"),("Negative",f"{(data.sentiment=='negative').sum():,}"),("Neutral",f"{(data.sentiment=='neutral').sum():,}")])
        st.write("The project combines labelled Laptop and Restaurant aspect-term datasets. Data split: 70% training, 15% validation, 15% testing.")
        st.pyplot(dataset_figure(data),clear_figure=True)
        st.caption("Exploratory Data Analysis")
