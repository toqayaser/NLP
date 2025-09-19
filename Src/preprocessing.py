import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# downloads (first run)
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def simple_spell_correction(text):
    # lightweight: use TextBlob spelling correction (slow on large datasets)
    try:
        from textblob import TextBlob
        return str(TextBlob(text).correct())
    except Exception:
        return text

def clean_text(text, do_spell_correction=False):
    text = str(text).lower()
    # remove punctuation
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    # remove numbers
    text = re.sub(r'\d+', ' ', text)
    # tokenize
    tokens = nltk.word_tokenize(text)
    # remove stopwords and short tokens
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    # lemmatize
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    cleaned = " ".join(tokens)
    if do_spell_correction:
        cleaned = simple_spell_correction(cleaned)
    return cleaned

def preprocess_dataframe(df, text_col='headline', do_spell_correction=False):
    df = df.copy()
    df['clean_headline'] = df[text_col].astype(str).apply(lambda x: clean_text(x, do_spell_correction))
    return df
