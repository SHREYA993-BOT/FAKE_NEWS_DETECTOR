import joblib

# Load the saved model and vectorizer
model = joblib.load('../saved_models/fake_news_model.pkl')
vectorizer = joblib.load('../saved_models/tfidf_vectorizer.pkl')

def predict_news(news_text):
    vectorized_text = vectorizer.transform([news_text])
    prediction = model.predict(vectorized_text)
    return "REAL News 🟢" if prediction[0] == 1 else "FAKE News 🔴"

if __name__ == "__main__":
    print("\n📰 Welcome to the Fake News Detector CLI App!")
    print("Type 'exit' to quit.\n")
    
    while True:
        news = input("Enter a news headline/article: ")
        if news.lower() == 'exit':
            print("Goodbye! 👋")
            break
        result = predict_news(news)
        print("🧠 Prediction:", result, "\n")
