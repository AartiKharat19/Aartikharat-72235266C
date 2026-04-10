import pandas as pd
import nltk
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize


# download once
nltk.download('punkt')
nltk.download('punkt_tab')

# load dataset
df = pd.read_csv("data.csv")

# check column names first
print("Columns in dataset:", df.columns)

# use correct column
text_data = (df['Make'] + " " + df['Model']).astype(str)

print("\nSample Data:")
print(text_data.head())

# -----------------------------
# 1. Bag of Words (Count)
# -----------------------------
count_vectorizer = CountVectorizer()
bow_matrix = count_vectorizer.fit_transform(text_data)

print("\nBag of Words (Count):")
print(bow_matrix.toarray())

print("\nFeature Names:")
print(count_vectorizer.get_feature_names_out())

# -----------------------------
# 2. Normalized Count
# -----------------------------
bow_array = bow_matrix.toarray()

# avoid division by zero
row_sums = bow_array.sum(axis=1, keepdims=True)
row_sums[row_sums == 0] = 1

normalized_bow = bow_array / row_sums

print("\nNormalized Count:")
print(normalized_bow)

# -----------------------------
# 3. TF-IDF
# -----------------------------
tfidf_vectorizer = TfidfVectorizer()
tfidf_matrix = tfidf_vectorizer.fit_transform(text_data)

print("\nTF-IDF Matrix:")
print(tfidf_matrix.toarray())

print("\nTF-IDF Feature Names:")
print(tfidf_vectorizer.get_feature_names_out())

# -----------------------------
# 4. Word2Vec
# -----------------------------
tokenized_data = []

for text in text_data:
    tokens = text.lower().split()
    if len(tokens) > 0:
        tokenized_data.append(tokens)

# train model
w2v_model = Word2Vec(
    sentences=tokenized_data,
    vector_size=50,
    window=3,
    min_count=1,
    workers=4
)

print("\nWord2Vec Example:")

# safe check
if len(tokenized_data) > 0 and len(tokenized_data[0]) > 0:
    word = tokenized_data[0][0]
    print("Word:", word)
    print("Vector:", w2v_model.wv[word])

    print("\nSimilar Words:")
    print(w2v_model.wv.most_similar(word))
else:
    print("No valid tokens found")