"""
Enhanced Companio Chatbot with LLM Integration and Dynamic Responses
Combines emotion recognition with intelligent career guidance
"""
import argparse
import logging
import os
import json
import uuid
import re
from datetime import datetime
from typing import Dict, List, Any, Optional
import pandas as pd
import requests
import random

from flask import Flask, request, jsonify, render_template
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d %(levelname)s %(module)s - %(funcName)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# ---------------------- CONFIGURATION ---------------------- #
EMOTION_API_URL = "http://localhost:10006"  # EmoBERTa emotion recognition service

# Load career dataset
CAREER_DATA_PATH = "Student Career Dataset/Student Career Dataset/Career Dataset.xlsx"

class EmotionRecognizer:
    """Enhanced emotion recognition using EmoBERTa model directly"""
    
    def __init__(self, model_name="tae898/emoberta-base"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.model.eval()
            self.model.to(self.device)
            self.emotions = ["neutral", "joy", "surprise", "anger", "sadness", "disgust", "fear"]
            self.id2emotion = {idx: emotion for idx, emotion in enumerate(self.emotions)}
            logging.info(f"EmoBERTa model loaded successfully on {self.device}")
        except Exception as e:
            logging.error(f"Failed to load EmoBERTa model: {e}")
            # Fallback to sentiment analysis
            self.model = pipeline("sentiment-analysis", return_all_scores=True)
            self.is_fallback = True
    
    def predict_emotion(self, text: str) -> Dict[str, float]:
        """Predict emotion from text"""
        try:
            if hasattr(self, 'is_fallback'):
                # Fallback sentiment analysis
                results = self.model(text)
                return {result['label'].lower(): result['score'] for result in results[0]}
            
            # EmoBERTa prediction
            tokens = self.tokenizer(text, truncation=True, return_tensors="pt")
            tokens = {k: v.to(self.device) for k, v in tokens.items()}
            
            with torch.no_grad():
                outputs = self.model(**tokens)
                probabilities = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
            
            return {self.id2emotion[idx]: prob.item() for idx, prob in enumerate(probabilities)}
        except Exception as e:
            logging.error(f"Emotion prediction failed: {e}")
            return {"neutral": 1.0}

class CareerAdvisor:
    """Career guidance system using the career dataset"""
    
    def __init__(self, dataset_path: str):
        self.career_data = None
        self.load_career_data(dataset_path)
    
    def load_career_data(self, dataset_path: str):
        """Load and process career dataset"""
        try:
            if os.path.exists(dataset_path):
                self.career_data = pd.read_excel(dataset_path)
                logging.info(f"Loaded career dataset with {len(self.career_data)} records")
            else:
                logging.warning(f"Career dataset not found at {dataset_path}")
                self.career_data = pd.DataFrame({"Career": [], "Skill": []})
        except Exception as e:
            logging.error(f"Failed to load career dataset: {e}")
            self.career_data = pd.DataFrame({"Career": [], "Skill": []})
    
    def get_career_recommendations(self, interests: List[str], skills: List[str] = None) -> List[Dict]:
        """Get career recommendations based on interests and skills"""
        if self.career_data is None or self.career_data.empty:
            return []
        
        recommendations = []
        interests_lower = [interest.lower() for interest in interests]
        
        for _, row in self.career_data.iterrows():
            career = row['Career']
            skill_list = str(row['Skill']).lower()
            
            # Check if any interest matches career or skills
            relevance_score = 0
            for interest in interests_lower:
                if interest in career.lower() or interest in skill_list:
                    relevance_score += 1
            
            if skills:
                for skill in skills:
                    if skill.lower() in skill_list:
                        relevance_score += 2
            
            if relevance_score > 0:
                recommendations.append({
                    "career": career,
                    "skills": row['Skill'],
                    "relevance": relevance_score
                })
        
        # Sort by relevance and return top 5
        recommendations.sort(key=lambda x: x['relevance'], reverse=True)
        return recommendations[:5]

class LLMResponseGenerator:
    """Generate dynamic responses using LLM"""
    
    def __init__(self):
        # Initialize with a fallback system since we don't have OpenAI API key
        self.templates = {
            "greeting": [
                "Hello! I'm Companio, your AI career counselor. I'm here to help you explore career paths and provide personalized guidance.",
                "Welcome to Companio! I combine emotion recognition with career guidance to provide you with the best possible advice.",
                "Hi there! I'm excited to help you discover your career potential. Let's start this journey together!"
            ],
            "career_suggestion": [
                "Based on your interests in {interests}, I'd recommend exploring {career}. This field requires skills in {skills}.",
                "Given your passion for {interests}, {career} could be a great fit for you. Key skills include: {skills}.",
                "I think {career} aligns well with your interests in {interests}. You'll want to develop skills in {skills}."
            ],
            "emotional_support": {
                "joy": [
                    "I love your enthusiasm! This positive energy will serve you well in your career journey.",
                    "Your excitement is contagious! Let's channel this energy into exploring amazing career opportunities.",
                    "What a great attitude! This optimism will be a huge asset in whatever career path you choose."
                ],
                "sadness": [
                    "I understand you might be feeling uncertain about your future. That's completely normal, and I'm here to help.",
                    "It's okay to feel overwhelmed sometimes. Let's take this one step at a time and find a path that excites you.",
                    "Your feelings are valid. Many successful people have felt this way. Let's work together to find your direction."
                ],
                "anger": [
                    "I can sense some frustration. Career decisions can be challenging, but we'll work through this together.",
                    "It's natural to feel frustrated when facing big decisions. Let's channel that energy into positive action.",
                    "I hear your concerns. Let's focus on finding solutions that align with your goals and values."
                ],
                "fear": [
                    "It's completely normal to feel anxious about career choices. I'll guide you through this step by step.",
                    "Fear often means you're about to grow. Let's explore your options in a safe, supportive way.",
                    "Career uncertainty can be scary, but remember - every expert was once a beginner. You've got this!"
                ],
                "surprise": [
                    "I love your curiosity! That's exactly the mindset that leads to exciting career discoveries.",
                    "Your openness to new ideas is fantastic! This quality will serve you well in any career.",
                    "Great question! Your willingness to explore shows you're on the right track."
                ],
                "neutral": [
                    "I'm here to help you explore your career options. What areas interest you most?",
                    "Let's work together to discover career paths that align with your interests and strengths.",
                    "I'm ready to provide personalized career guidance. What would you like to know?"
                ]
            }
        }
    
    def generate_response(self, user_input: str, emotion: str, emotion_confidence: float, 
                         context: Dict, career_recommendations: List[Dict] = None) -> str:
        """Generate dynamic response based on emotion and context"""
        
        # Start with emotional response if confidence is high
        response_parts = []
        
        if emotion_confidence > 0.3 and emotion in self.templates["emotional_support"]:
            emotional_response = random.choice(self.templates["emotional_support"][emotion])
            response_parts.append(emotional_response)
        
        # Add career-specific guidance
        if career_recommendations:
            top_recommendation = career_recommendations[0]
            career_response = random.choice(self.templates["career_suggestion"]).format(
                interests=user_input.lower(),
                career=top_recommendation["career"],
                skills=top_recommendation["skills"][:100] + "..." if len(top_recommendation["skills"]) > 100 else top_recommendation["skills"]
            )
            response_parts.append(career_response)
        
        # Add contextual follow-up
        if not response_parts:
            response_parts.append(random.choice(self.templates["greeting"]))
        
        # Add helpful follow-up question
        follow_ups = [
            "What specific aspects of this field interest you most?",
            "Would you like to know more about the educational requirements?",
            "Are there particular skills you'd like to develop?",
            "What's your timeline for making this career transition?"
        ]
        
        if career_recommendations:
            response_parts.append(random.choice(follow_ups))
        
        return " ".join(response_parts)

class EnhancedCompanioBot:
    """Main chatbot class integrating all components"""
    
    def __init__(self):
        self.emotion_recognizer = EmotionRecognizer()
        self.career_advisor = CareerAdvisor(CAREER_DATA_PATH)
        self.llm_generator = LLMResponseGenerator()
        self.conversation_sessions = {}
    
    def extract_interests_and_skills(self, text: str) -> tuple:
        """Extract interests and skills from user input using keyword matching"""
        
        # Define keyword mappings
        interest_keywords = {
            "technology": ["tech", "technology", "computer", "software", "programming", "coding", "ai", "artificial intelligence"],
            "healthcare": ["health", "medical", "doctor", "nurse", "medicine", "therapy", "patient"],
            "business": ["business", "management", "finance", "accounting", "marketing", "sales"],
            "education": ["teaching", "education", "school", "training", "learning"],
            "creative": ["art", "design", "creative", "music", "writing", "photography"],
            "engineering": ["engineering", "mechanical", "electrical", "civil", "construction"],
            "science": ["science", "research", "laboratory", "biology", "chemistry", "physics"],
            "data": ["data", "analytics", "statistics", "analysis", "big data"]
        }
        
        skill_keywords = {
            "programming": ["python", "java", "javascript", "coding", "programming"],
            "communication": ["communication", "speaking", "presentation", "writing"],
            "leadership": ["leadership", "management", "team", "leading"],
            "analysis": ["analytical", "problem solving", "critical thinking", "analysis"],
            "creativity": ["creative", "innovative", "artistic", "design"]
        }
        
        text_lower = text.lower()
        interests = []
        skills = []
        
        # Extract interests
        for interest, keywords in interest_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                interests.append(interest)
        
        # Extract skills
        for skill, keywords in skill_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                skills.append(skill)
        
        return interests, skills
    
    def process_message(self, user_input: str, session_id: str = None) -> Dict:
        """Process user message and generate response"""
        
        if not session_id:
            session_id = str(uuid.uuid4())
        
        # Initialize session if new
        if session_id not in self.conversation_sessions:
            self.conversation_sessions[session_id] = {
                "created_at": datetime.now().isoformat(),
                "messages": [],
                "user_profile": {
                    "interests": [],
                    "skills": [],
                    "emotional_patterns": []
                }
            }
        
        session = self.conversation_sessions[session_id]
        
        # Recognize emotion
        emotions = self.emotion_recognizer.predict_emotion(user_input)
        dominant_emotion = max(emotions, key=emotions.get)
        emotion_confidence = emotions[dominant_emotion]
        
        # Extract interests and skills
        interests, skills = self.extract_interests_and_skills(user_input)
        
        # Update user profile
        session["user_profile"]["interests"].extend(interests)
        session["user_profile"]["skills"].extend(skills)
        session["user_profile"]["emotional_patterns"].append({
            "emotion": dominant_emotion,
            "confidence": emotion_confidence,
            "timestamp": datetime.now().isoformat()
        })
        
        # Get career recommendations
        all_interests = list(set(session["user_profile"]["interests"]))
        all_skills = list(set(session["user_profile"]["skills"]))
        career_recommendations = self.career_advisor.get_career_recommendations(all_interests, all_skills)
        
        # Generate response
        response_text = self.llm_generator.generate_response(
            user_input, dominant_emotion, emotion_confidence, 
            session, career_recommendations
        )
        
        # Store message
        message = {
            "user_input": user_input,
            "bot_response": response_text,
            "emotion": dominant_emotion,
            "emotion_confidence": emotion_confidence,
            "emotions_all": emotions,
            "career_recommendations": career_recommendations,
            "timestamp": datetime.now().isoformat()
        }
        session["messages"].append(message)
        
        return {
            "response": response_text,
            "emotion": dominant_emotion,
            "emotion_confidence": emotion_confidence,
            "emotions_all": emotions,
            "career_recommendations": career_recommendations,
            "session_id": session_id,
            "interests_detected": interests,
            "skills_detected": skills
        }

# Flask Application
app = Flask(__name__)
companio_bot = EnhancedCompanioBot()

@app.route('/')
def index():
    """Serve the enhanced chatbot interface"""
    return render_template('enhanced_index.html')

@app.route('/chat', methods=['POST'])
def chat():
    """Handle chat requests"""
    try:
        data = request.json
        user_input = data.get('message', '')
        session_id = data.get('session_id')
        
        if not user_input.strip():
            return jsonify({"error": "Empty message"}), 400
        
        result = companio_bot.process_message(user_input, session_id)
        return jsonify(result)
    
    except Exception as e:
        logging.error(f"Chat error: {e}")
        return jsonify({"error": "Internal server error"}), 500

@app.route('/session/<session_id>/history', methods=['GET'])
def get_session_history(session_id):
    """Get conversation history for a session"""
    if session_id in companio_bot.conversation_sessions:
        return jsonify(companio_bot.conversation_sessions[session_id])
    return jsonify({"error": "Session not found"}), 404

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "timestamp": datetime.now().isoformat()})

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enhanced Companio Chatbot")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host IP address")
    parser.add_argument("--port", type=int, default=5000, help="Port number")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    
    args = parser.parse_args()
    
    logging.info("Starting Enhanced Companio Chatbot...")
    app.run(host=args.host, port=args.port, debug=args.debug)