
from src.preprocessing import preprocess_dataframe
from src.models import train_and_evaluate_models_if_labels
from src.summarization import summarize_text
import os

DATA_RAW_PATH = "data/raw/financial_headlines.csv"
PROCESSED_PATH = "data/processed/financial_headlines_processed.csv"

def ensure_data_downloaded():
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    # download via kaggle CLI (user must have kaggle.json)
    cmd = "kaggle datasets download -d notlucasp/financial-news-headlines -p data/raw --unzip"
    print("Running:", cmd)
    os.system(cmd)

def main():
    # 1. download (user must have kaggle.json properly configured)
    ensure_data_downloaded()

    # 2. EDA
    df = load_raw_data(DATA_RAW_PATH)
    basic_info(df)
    plot_headline_lengths(df)

    # 3. Preprocessing
    df_proc = preprocess_dataframe(df, text_col="headline")
    df_proc.to_csv(PROCESSED_PATH, index=False)
    print("Saved processed data to", PROCESSED_PATH)

    # 4. If no sentiment labels, create them using a pretrained sentiment pipeline (optional)
    df_labeled = add_sentiment_labels_if_missing(df_proc, text_col="clean_headline", save_path=PROCESSED_PATH)

    # 5. Clustering (TF-IDF + KMeans) - print sample headlines per cluster
    run_clustering_print_samples(df_labeled["clean_headline"].tolist(), n_clusters=5, sample_per_cluster=3)

    # 6. If labels present, train/evaluate ML models
    train_and_evaluate_models_if_labels(df_labeled, text_col="clean_headline", label_col="sentiment_label")

    # 7. Example summarization (first headline)
    from src.summarization import summarize_text
    first_text = df["headline"].astype(str).iloc[0]
    print("\nExample summarization of first headline:")
    print("Orig:", first_text)
    try:
        print("Summary:", summarize_text(first_text))
    except Exception as e:
        print("Summarization failed (maybe no transformer model cached):", e)

if __name__ == "__main__":
    main()
