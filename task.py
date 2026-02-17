import re
import pandas as pd
from nltk.corpus import stopwords
import nltk
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

nltk.data.path.append(r'C:\Users\jaspi\nltk_data')

nltk.download('wordnet', download_dir=r'C:\Users\jaspi\nltk_data')
nltk.download('omw-1.4', download_dir=r'C:\Users\jaspi\nltk_data')
# loading the dataset
data = pd.read_csv("Resume_dataset.csv")
#  Cleaning text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\S+@\S+", "", text)   # remove emails
    text = re.sub(r"\d+", "", text)       # remove numbers
    text = re.sub(r"[^a-z\s]", "", text)  # remove punctuation
    text = re.sub(r"\s+", " ", text).strip()
    return text

data["cleaned_text"] = data["Resume_Text"].apply(clean_text)
print("Data After Cleaning:\n", data["cleaned_text"])

# tokenization
def tokenize_text(text):
    return str(text).split()

data["tokens_before_stopwords"] = data["cleaned_text"].apply(tokenize_text)
print("\nTokens before stopwords removal:\n", data["tokens_before_stopwords"])


stop_words = set(stopwords.words("english"))
# stopwords removal
def remove_stopwords(tokens):
    return [w for w in tokens if w not in stop_words]

data["tokens_after_stopwords"] = data["tokens_before_stopwords"].apply(remove_stopwords)

print("\nTokens after stopwords removal:\n", data["tokens_after_stopwords"])

# lemmatization
from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()
def lemmatize_tokens(tokens):
    return [lemmatizer.lemmatize(word) for word in tokens]
data["lemmatize_tokens"] = data["tokens_after_stopwords"].apply(lemmatize_tokens)
print("\nLemmatized tokens:\n", data["lemmatize_tokens"])
data["final_text"] = data["lemmatize_tokens"].apply(lambda x: " ".join(x))
print("\nFinal text for TF-IDF:\n", data["final_text"].head())

X = data["final_text"]
y = data["Category"]  


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

vec_uni = TfidfVectorizer(ngram_range=(1,1))

X_train_uni = vec_uni.fit_transform(X_train)
X_test_uni = vec_uni.transform(X_test)

clf_uni = LogisticRegression(max_iter=1000)
clf_uni.fit(X_train_uni, y_train)

y_pred_uni = clf_uni.predict(X_test_uni)

acc_uni = accuracy_score(y_test, y_pred_uni)
print("Unigram Accuracy:", acc_uni)

vec_bi = TfidfVectorizer(ngram_range=(1,2))

X_train_bi = vec_bi.fit_transform(X_train)
X_test_bi = vec_bi.transform(X_test)

clf_bi = LogisticRegression(max_iter=1000)
clf_bi.fit(X_train_bi, y_train)

y_pred_bi = clf_bi.predict(X_test_bi)

acc_bi = accuracy_score(y_test, y_pred_bi)
print("  Unigram + Bigram Accuracy:", acc_bi)
print("\n Accuracy Comparison")
print("Unigram TF-IDF       :", acc_uni)
print("Unigram + Bigram TF-IDF :", acc_bi)

# tuned

vec_tuned = TfidfVectorizer(
    ngram_range=(1,2),
    max_features=3000,
    min_df=2,
    max_df=0.8
)

X_train_t = vec_tuned.fit_transform(X_train)
X_test_t = vec_tuned.transform(X_test)

clf_t = LogisticRegression(max_iter=1000)
clf_t.fit(X_train_t, y_train)

pred_t = clf_t.predict(X_test_t)
acc_tuned = accuracy_score(y_test, pred_t)
print("Tuned TF-IDF Accuracy   :", acc_tuned)
