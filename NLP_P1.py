import nltk
from nltk.tokenize import WhitespaceTokenizer, wordpunct_tokenize, TreebankWordTokenizer, TweetTokenizer
from nltk.tokenize import MWETokenizer
from nltk.stem import PorterStemmer, SnowballStemmer
from nltk.stem import WordNetLemmatizer

# download required data (run once)
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')

text = "Hello there! I am learning NLP. I love playing cricket and watching matches."

print("Original Text:")
print(text)

# 1. Whitespace Tokenization
ws = WhitespaceTokenizer()
print("\nWhitespace Tokenization:")
print(ws.tokenize(text))

# 2. Punctuation based Tokenization
print("\nPunctuation Tokenization:")
print(wordpunct_tokenize(text))

# 3. Treebank Tokenization
tb = TreebankWordTokenizer()
print("\nTreebank Tokenization:")
print(tb.tokenize(text))

# 4. Tweet Tokenization
tt = TweetTokenizer()
print("\nTweet Tokenization:")
print(tt.tokenize(text))

# 5. MWE Tokenization (Multi Word Expressions)
mwe = MWETokenizer([('New', 'York'), ('cricket', 'match')])
print("\nMWE Tokenization:")
print(mwe.tokenize(text.split()))

# 6. Stemming
porter = PorterStemmer()
snowball = SnowballStemmer("english")

words = ws.tokenize(text)

print("\nPorter Stemming:")
print([porter.stem(word) for word in words])

print("\nSnowball Stemming:")
print([snowball.stem(word) for word in words])

# 7. Lemmatization
lemmatizer = WordNetLemmatizer()

print("\nLemmatization:")
print([lemmatizer.lemmatize(word) for word in words])