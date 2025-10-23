from advanced_companio_chatbot import CareerRecommendationML, EmotionRecognizer
import json

print("Testing Advanced Companio Chatbot Components...")

# Test Emotion Recognition
print("\n1. Testing Emotion Recognition (RoBERTa-based EmoBERTa):")
emotion_recognizer = EmotionRecognizer()

test_texts = [
    "I'm so excited about studying computer science!",
    "I feel lost and don't know what career to choose",
    "This is so frustrating, I hate making decisions",
    "I'm scared about my future career prospects"
]

for text in test_texts:
    emotions = emotion_recognizer.predict_emotion(text)
    dominant_emotion = max(emotions, key=emotions.get)
    confidence = emotions[dominant_emotion]
    print(f"Text: '{text}'")
    print(f"Emotion: {dominant_emotion} ({confidence:.3f} confidence)")
    print()

# Test ML Career Recommendation Model
print("2. Testing ML Career Recommendation Model:")
career_ml = CareerRecommendationML('Student Career Dataset/Student Career Dataset/Career Dataset.xlsx')

test_interests = [
    "I love programming, coding, and technology",
    "I'm interested in helping people and healthcare",
    "I enjoy science, research, and discovery",
    "I like business, finance, and management"
]

for interest in test_interests:
    recommendations = career_ml.predict_careers(interest, top_k=3)
    print(f"Interest: '{interest}'")
    print("Top 3 Career Recommendations:")
    for i, rec in enumerate(recommendations, 1):
        print(f"  {i}. {rec['career']} (confidence: {rec['confidence']:.3f})")
    print()

print("✅ All components tested successfully!")
print(f"✅ ML Model Trained: {career_ml.model_trained}")
print("✅ Advanced Companio is ready for use!")