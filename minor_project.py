# Complete Pipeline
import re
import pandas as pd
import logging
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

logging.basicConfig(level=logging.INFO,
        filename="app.log",
        format="%(asctime)s - %(levelname)s - %(message)s")

data= pd.read_csv("Resume_dataset.csv") 

# cleaning
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\S+@\S+", "", text)   # remove emails
    text = re.sub(r"\d+", "", text)       # remove numbers
    text = re.sub(r"[^a-z\s]", "", text)  # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()
    return text
data["cleaned_text"] = data["Resume_Text"].apply(clean_text)
logging.info(f"Data After Cleaning:\n {data["cleaned_text"]}")


# tokenization
def tokenize_text(text):
    return str(text).split()

data["tokens_before_stopwords"] = data["cleaned_text"].apply(tokenize_text)
logging.info(f"\nTokens before stopwords removal:\n {data["tokens_before_stopwords"]}")



stop_words = set(stopwords.words("english"))
# stopwords removal
def remove_stopwords(tokens):
    return [w for w in tokens if w not in stop_words]

data["tokens_after_stopwords"] = data["tokens_before_stopwords"].apply(remove_stopwords)

# lemmatization
from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()
def lemmatize_tokens(tokens):
    return [lemmatizer.lemmatize(word) for word in tokens]
data["lemmatize_tokens"] = data["tokens_after_stopwords"].apply(lemmatize_tokens)
logging.info(f"\nLemmatized tokens:\n {data["lemmatize_tokens"]}")
data["final_text"] = data["lemmatize_tokens"].apply(lambda x: " ".join(x))
logging.info(f"\nFinal text for TF-IDF:\n  {data["final_text"].head()}")


# Tfidf 
tfidf = TfidfVectorizer(
    max_features=3000,
    min_df=1,
    max_df=1.0,
    ngram_range=(1,2)
)

X = tfidf.fit_transform(data["final_text"])
y = data["Category"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
logging.info(f"Classification Report:\n{classification_report(y_test, y_pred)}")



def predict_resume_category(text, model, vectorizer):
    # cleaning
    text = clean_text(text)
    # tokenization
    tokens = tokenize_text(text)
    # stopword removal
    tokens = remove_stopwords(tokens)
    # lemmatization
    tokens = lemmatize_tokens(tokens)
    final_text = " ".join(tokens)
    #TF-IDF transform
    text_vector = vectorizer.transform([final_text])
    #prediction
    prediction = model.predict(text_vector)[0]
    return prediction

sample_text = "Developed responsive web apps using React and JavaScript"
predicted_category = predict_resume_category(sample_text, model, tfidf)
logging.info(f"Predicted Category: {predicted_category}")
print(predicted_category)









