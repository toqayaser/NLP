import streamlit as st
import pandas as pd
from src.preprocessing import clean_text
from src.summarization import summarize_text
from src.sentiment_labeler import label_sentiment_list

st.set_page_config(page_title="Financial News NLP", layout="wide")
st.title("Financial News NLP Playground")

st.sidebar.header("Actions")
action = st.sidebar.selectbox("Choose action", ["Single headline test", "Run on dataset (preview)"])

if action == "Single headline test":
    txt = st.text_area("Paste a headline", height=120)
    if st.button("Run"):
        cleaned = clean_text(txt)
        st.write("Cleaned:", cleaned)
        # sentiment
        try:
            sent = label_sentiment_list([txt])
            st.write("Sentiment (pretrained):", sent[0])
        except Exception as e:
            st.write("Sentiment failed:", e)
        # summarization
        try:
            s = summarize_text(txt)
            st.write("Summary:", s)
        except Exception as e:
            st.write("Summarization failed:", e)

else:
    st.write("Upload processed CSV (with clean_headline column) to preview clustering/sentiment samples.")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.dataframe(df.head())
