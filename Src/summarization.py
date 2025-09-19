from transformers import pipeline

def summarize_text(text, max_length=60, min_length=5):
    summarizer = pipeline("summarization")
    out = summarizer(text, max_length=max_length, min_length=min_length, do_sample=False)
    return out[0]['summary_text']


