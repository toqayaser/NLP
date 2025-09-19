from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from src.evaluation import evaluate

def train_and_evaluate_models_if_labels(df, text_col='clean_headline', label_col='sentiment_label'):
    if label_col not in df.columns:
        print("No labels found — skipping supervised training.")
        return
    X_texts = df[text_col].astype(str).tolist()
    y = df[label_col].astype(str).tolist()

    vectorizer = TfidfVectorizer(stop_words='english', max_features=2000)
    X = vectorizer.fit_transform(X_texts)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Logistic
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    print("\n--- Logistic Regression ---")
    evaluate(lr, X_test, y_test)

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    print("\n--- Random Forest ---")
    evaluate(rf, X_test, y_test)

    # SVM
    svm = SVC(kernel='linear', probability=True)
    svm.fit(X_train, y_train)
    print("\n--- SVM ---")
    evaluate(svm, X_test, y_test)
