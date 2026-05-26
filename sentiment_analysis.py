import pandas as pd
import nltk
import string

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Download stopwords
nltk.download('stopwords')

# Dataset
data = {
    'Review': [
        'This product is amazing',
        'I love this phone',
        'Worst experience ever',
        'Very bad quality',
        'Excellent service',
        'I am very happy',
        'Not good at all',
        'Terrible product',
        'Best purchase',
        'I hate this item'
    ],

    'Sentiment': [
        'Positive',
        'Positive',
        'Negative',
        'Negative',
        'Positive',
        'Positive',
        'Negative',
        'Negative',
        'Positive',
        'Negative'
    ]
}

df = pd.DataFrame(data)

# NLP Cleaning
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):

    text = text.lower()

    text = text.translate(str.maketrans('', '', string.punctuation))

    words = text.split()

    words = [stemmer.stem(word) for word in words if word not in stop_words]

    return " ".join(words)

df['Cleaned_Review'] = df['Review'].apply(clean_text)

# Feature Extraction
vectorizer = CountVectorizer()

X = vectorizer.fit_transform(df['Cleaned_Review'])

y = df['Sentiment']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model Training
model = MultinomialNB()

model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Custom Input
sample = ["This phone is fantastic"]

sample_clean = [clean_text(text) for text in sample]

sample_vector = vectorizer.transform(sample_clean)

prediction = model.predict(sample_vector)

print("\nCustom Review Sentiment:", prediction[0])