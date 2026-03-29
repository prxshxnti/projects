import re
import nltk
nltk.download('punkt_tab')
nltk.download('stopwords')
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, wordnet
import unicodedata
from textblob import TextBlob
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer
nltk.download('wordnet')
nltk.download('omw-1.4')

stemmer = PorterStemmer()
lemmatiser = WordNetLemmatizer()

# pip install nltk

# pip install spacy
# python -m spacy download en_core_web_sm

# pip install textblob
# python -m textblob.download_corpora

def load_data(filename):
    lines = []
    with open(filename, "r") as f:
        text = f.read()
        lines.extend(text.split('\n'))
    return lines

def remove_urls_emails(text):
    """
    "Contact me at NLP@example.com or visit https://example.com for info."
    "Contact me at  or visit  for info."
    """
    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', '', text)
    # Remove emails
    text = re.sub(r'\S+@\S+', '', text)
    return text

def normalize(line):
    words = []
    for word in line.split():
        words.append(re.sub(r'(.)\1+', r'\1\1', word))
    return " ".join(words)

ABBREVIATIONS = {
    "idk": "I do not know",
    "wtf" : "what the hell",
    "btw": "by the way",
    "lol": "laughing out loud",
    "brb": "be right back",
    "omg": "oh my god",
    "bff": "best friend forever",
    "thx": "thanks",
    "pls": "please",
    "cuz": "because",
    "gr8": "great"
}

def normalize_unicode(line):
    normalized = unicodedata.normalize("NFKD", line) # this breaks e` as e + ` : breaks into two characters
    unicode_removed = normalized.encode("ascii", "ignore") # converts all characters to ascii, unicodes doesn't have ascii so on error it gets dropped
    return unicode_removed.decode("ascii") # return ascii sentence back to english string

def stemming(line):
    """
    What it does: Cuts words down to their root by chopping off suffixes.
    Example:
    "running" → "run"
    "happiness" → "happi" (note: not always a real word)
    """
    words = line.split()
    stemmed = [stemmer.stem(word) for word in words]
    return " ".join(stemmed)

def lemmatization(line):
    """
    What it does: Reduces words to their dictionary/base form, considering POS (part of speech).
    Example:
    "running" → "run"
    "better" → "good"
    """
    words = line.split()
    # Ip : ["running", "better", "cats", "studies"]
    # lemmatized = [lemmatiser.lemmatize(word) for word in words] #['running', 'better', 'cat', 'study']
    lemmatized = [lemmatiser.lemmatize(word, pos='v') for word in words] #['run', 'better', 'cat', 'study'] better accuracy

    return " ".join(lemmatized)

# Lowercase
# Remove URLs/emails
# Remove unwanted characters (keep Unicode letters)
# Normalize repeated characters
# Expand abbreviations
# Spelling correction
# Unicode normalization
# Lemmatization
# Tokenization
# Stopword removal

def preprocessing(lines):
    # Layer 1 : Lowercasing and cleaning

    # Convert to lowercase which also reduces vocabulary size
    lines = [line.lower() for line in lines]
    # Remove urls and emails
    lines = [remove_urls_emails(line) for line in lines]
    # Keep only lowercase alphabets and white spaces - removes punctuation, emojis, filler dots ..., digits
    # lines = [re.sub(r"[^a-z\s']", '', line) for line in lines]
    lines = [re.sub(r"[^\w\s']", '', line, flags=re.UNICODE) for line in lines] # keeps all unicode and digits. best for unicode normalization later

    # Layer 2 : Normalization, abbreviation expansion, Lemmatization

    # Normalize repeated characters
    normalized = [normalize(line) for line in lines]
    # Handle ABBREVIATIONS
    normalized = [" ".join([ABBREVIATIONS.get(word, word) for word in line.split()]) for line in normalized]
    # Spelling correction
    normalized = [str(TextBlob(line).correct()) for line in normalized] # correct only after expanding abbreviations
    # Normalize unicode characters cafe` -> cafe
    normalized = [normalize_unicode(line) for line in normalized]
    # print_setup(lines, normalized)
    #Reduce words to their base form - Stemming and Lemmatization
    normalized = [lemmatization(line) for line in normalized]

    # Tokenization - splits by whitespace, contractions and treats punctuations as separate token if present
    tokenized = [word_tokenize(line) for line in normalized]
    # Remove stop words
    stop_words = set(stopwords.words('english'))
    # print(list(stop_words)[:5])
    tokenized = [[token for token in tokens if token not in stop_words] for tokens in tokenized ]

    return tokenized

def print_setup(before, after):
    print(f"Before -> After")
    for i in range(len(before)):
        print(f"{before[i]}  ->  {after[i]}")

if __name__ == "__main__":
    data = load_data("dataset.txt")
    data = preprocessing(data)
    print(data)
    # print(data[0])
    # print(len(data))