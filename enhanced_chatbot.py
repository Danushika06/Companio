"""
Enhanced Emotional Support Chatbot for Personalized Learning
Integrates emotion recognition, course recommendations, and adaptive learning paths
"""
import argparse
import logging
import os
import json
import uuid
from datetime import datetime
from typing import Dict, List, Any
import pandas as pd

import jsonpickle
import torch
from flask import Flask, request, jsonify, render_template
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d %(levelname)s %(module)s - %(funcName)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# ---------------------- GLOBAL VARIABLES ---------------------- #
emotions = [
    "neutral",
    "joy",
    "surprise", 
    "anger",
    "sadness",
    "disgust",
    "fear",
]
id2emotion = {idx: emotion for idx, emotion in enumerate(emotions)}

# Emotional response templates
EMOTION_RESPONSES = {
    "joy": {
        "tone": "enthusiastic",
        "phrases": ["That's wonderful!", "I'm so excited to help you!", "Great to hear your enthusiasm!"],
        "encouragement": "Your positive energy is amazing! Let's channel that into some fantastic learning opportunities."
    },
    "sadness": {
        "tone": "supportive",
        "phrases": ["I understand this might be challenging.", "It's okay to feel this way.", "I'm here to support you through this."],
        "encouragement": "Remember, every expert was once a beginner. Let's take small steps together to build your confidence."
    },
    "anger": {
        "tone": "calm",
        "phrases": ["I can sense your frustration.", "Let's work through this together.", "It's natural to feel overwhelmed sometimes."],
        "encouragement": "Let's turn that energy into motivation! I'll help you find resources that match your pace."
    },
    "fear": {
        "tone": "reassuring",
        "phrases": ["It's completely normal to feel uncertain.", "You're not alone in this.", "Let's break this down into manageable steps."],
        "encouragement": "Fear often means you're about to learn something new. I'll be with you every step of the way."
    },
    "surprise": {
        "tone": "engaging",
        "phrases": ["That's interesting!", "I love your curiosity!", "Great question!"],
        "encouragement": "Your curiosity is your superpower! Let's explore some exciting learning paths together."
    },
    "disgust": {
        "tone": "understanding",
        "phrases": ["I understand this topic might not appeal to you right now.", "Let's find a different approach.", "Everyone has different learning preferences."],
        "encouragement": "Sometimes we need to find the right angle to make things click. Let me suggest some alternative approaches."
    },
    "neutral": {
        "tone": "friendly",
        "phrases": ["I'm here to help!", "Let's explore your options.", "What would you like to learn about?"],
        "encouragement": "I'm excited to help you discover new learning opportunities that match your interests!"
    }
}

# Grade levels and subjects mapping
GRADE_SUBJECTS = {
    "elementary": ["Mathematics", "English", "Science", "Social Studies", "Art", "Music", "Physical Education"],
    "middle": ["Algebra", "Geometry", "Literature", "Biology", "Chemistry", "Physics", "History", "Geography", "Computer Science"],
    "high": ["Advanced Mathematics", "Calculus", "AP English", "AP Sciences", "World History", "Psychology", "Economics", "Programming", "Foreign Languages"],
    "college": ["Data Science", "Software Engineering", "Business Administration", "Psychology", "Biology", "Chemistry", "Physics", "Literature", "Philosophy", "Economics"]
}

# Learning resources database
LEARNING_RESOURCES = {
    "Mathematics": {
        "elementary": [
            {"title": "Khan Academy Kids Math", "url": "https://www.khanacademy.org/kids", "type": "interactive"},
            {"title": "Prodigy Math Game", "url": "https://www.prodigygame.com/", "type": "game"},
        ],
        "middle": [
            {"title": "Khan Academy Algebra", "url": "https://www.khanacademy.org/math/algebra", "type": "course"},
            {"title": "IXL Math Practice", "url": "https://www.ixl.com/math/", "type": "practice"},
        ],
        "high": [
            {"title": "Khan Academy Calculus", "url": "https://www.khanacademy.org/math/calculus-1", "type": "course"},
            {"title": "Wolfram Alpha", "url": "https://www.wolframalpha.com/", "type": "tool"},
        ],
        "college": [
            {"title": "MIT OpenCourseWare Mathematics", "url": "https://ocw.mit.edu/courses/mathematics/", "type": "course"},
            {"title": "Coursera Mathematics Courses", "url": "https://www.coursera.org/browse/math-and-logic", "type": "platform"},
        ]
    },
    "Science": {
        "elementary": [
            {"title": "NASA Kids Club", "url": "https://www.nasa.gov/audience/forkids/kidsclub/flash/", "type": "interactive"},
            {"title": "Mystery Science", "url": "https://mysteryscience.com/", "type": "course"},
        ],
        "middle": [
            {"title": "CK-12 Biology", "url": "https://www.ck12.org/biology/", "type": "textbook"},
            {"title": "PhET Interactive Simulations", "url": "https://phet.colorado.edu/", "type": "simulation"},
        ],
        "high": [
            {"title": "Khan Academy AP Biology", "url": "https://www.khanacademy.org/science/ap-biology", "type": "course"},
            {"title": "Coursera Science Courses", "url": "https://www.coursera.org/browse/physical-science-and-engineering", "type": "platform"},
        ],
        "college": [
            {"title": "MIT OpenCourseWare Biology", "url": "https://ocw.mit.edu/courses/biology/", "type": "course"},
            {"title": "Nature Education", "url": "https://www.nature.com/scitable/", "type": "resource"},
        ]
    },
    "Computer Science": {
        "middle": [
            {"title": "Scratch Programming", "url": "https://scratch.mit.edu/", "type": "programming"},
            {"title": "Code.org", "url": "https://code.org/", "type": "course"},
        ],
        "high": [
            {"title": "Python.org Tutorial", "url": "https://docs.python.org/3/tutorial/", "type": "tutorial"},
            {"title": "Codecademy", "url": "https://www.codecademy.com/", "type": "platform"},
        ],
        "college": [
            {"title": "MIT OpenCourseWare CS", "url": "https://ocw.mit.edu/courses/electrical-engineering-and-computer-science/", "type": "course"},
            {"title": "GitHub Learning Lab", "url": "https://lab.github.com/", "type": "practical"},
        ]
    }
}

tokenizer = None
model = None
device = None
career_data = None
conversation_memory = {}

app = Flask(__name__)

# --------------------------------------------------------------- #

class ConversationManager:
    def __init__(self):
        self.conversations = {}
    
    def get_or_create_session(self, session_id: str) -> Dict:
        if session_id not in self.conversations:
            self.conversations[session_id] = {
                "history": [],
                "user_profile": {
                    "interests": [],
                    "grade_level": None,
                    "learning_style": None,
                    "goals": [],
                    "emotional_patterns": [],
                    "performance_data": {}
                },
                "created_at": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat()
            }
        return self.conversations[session_id]
    
    def add_message(self, session_id: str, message: str, emotion: str, response: str):
        session = self.get_or_create_session(session_id)
        session["history"].append({
            "timestamp": datetime.now().isoformat(),
            "user_message": message,
            "detected_emotion": emotion,
            "bot_response": response
        })
        session["user_profile"]["emotional_patterns"].append({
            "emotion": emotion,
            "timestamp": datetime.now().isoformat(),
            "context": message[:100]  # Store first 100 chars for context
        })
        session["last_updated"] = datetime.now().isoformat()
    
    def update_user_profile(self, session_id: str, updates: Dict):
        session = self.get_or_create_session(session_id)
        for key, value in updates.items():
            if key in session["user_profile"]:
                if isinstance(session["user_profile"][key], list):
                    if isinstance(value, list):
                        session["user_profile"][key].extend(value)
                    else:
                        session["user_profile"][key].append(value)
                else:
                    session["user_profile"][key] = value

conversation_manager = ConversationManager()

def load_career_data():
    """Load career dataset"""
    global career_data
    try:
        career_data = pd.read_excel("Student Career Dataset/Student Career Dataset/Career Dataset.xlsx")
        logging.info(f"Loaded career dataset with {len(career_data)} entries")
    except Exception as e:
        logging.error(f"Error loading career dataset: {e}")
        career_data = pd.DataFrame()

def load_tokenizer_model(model_type: str, device_: str) -> None:
    """Load tokenizer and model for emotion recognition"""
    if "large" in model_type.lower():
        model_type = "emoberta-large"
    elif "base" in model_type.lower():
        model_type = "emoberta-base"
    else:
        raise ValueError(f"{model_type} is not a valid model type! Should be 'base' or 'large'.")

    if not os.path.isdir(model_type):
        model_type = f"tae898/{model_type}"

    global device, tokenizer, model
    device = device_
    tokenizer = AutoTokenizer.from_pretrained(model_type)
    model = AutoModelForSequenceClassification.from_pretrained(model_type)
    model.eval()
    model.to(device)
    logging.info(f"Loaded {model_type} model on {device}")

def predict_emotion(text: str) -> Dict[str, float]:
    """Predict emotion from text"""
    if not tokenizer or not model:
        return {"neutral": 1.0}
    
    tokens = tokenizer(text, truncation=True, return_tensors="pt")
    tokens = {k: v.to(device) for k, v in tokens.items()}
    
    with torch.no_grad():
        outputs = model(**tokens)
        probabilities = torch.softmax(outputs.logits, dim=1).squeeze().cpu().numpy()
    
    return {id2emotion[idx]: float(prob) for idx, prob in enumerate(probabilities)}

def get_dominant_emotion(emotion_scores: Dict[str, float]) -> str:
    """Get the emotion with highest probability"""
    return max(emotion_scores.items(), key=lambda x: x[1])[0]

def generate_emotional_response(emotion: str, context: str = "") -> str:
    """Generate emotionally appropriate response"""
    emotion_info = EMOTION_RESPONSES.get(emotion, EMOTION_RESPONSES["neutral"])
    import random
    phrase = random.choice(emotion_info["phrases"])
    encouragement = emotion_info["encouragement"]
    return f"{phrase} {encouragement}"

def get_course_recommendations(grade_level: str, subject: str, interests: List[str] = None) -> List[Dict]:
    """Get course recommendations based on grade level and subject"""
    recommendations = []
    
    # Get resources from our database
    if subject in LEARNING_RESOURCES and grade_level in LEARNING_RESOURCES[subject]:
        recommendations.extend(LEARNING_RESOURCES[subject][grade_level])
    
    # Add personalized recommendations based on interests
    if interests:
        for interest in interests:
            if interest.lower() in subject.lower():
                recommendations.append({
                    "title": f"Personalized {subject} for {interest} enthusiasts",
                    "url": "#personalized-content",
                    "type": "personalized",
                    "description": f"Tailored {subject} content focusing on {interest} applications"
                })
    
    return recommendations

def create_learning_path(user_profile: Dict) -> Dict:
    """Create adaptive learning path based on user profile"""
    learning_path = {
        "path_id": str(uuid.uuid4()),
        "created_at": datetime.now().isoformat(),
        "user_grade": user_profile.get("grade_level", "unknown"),
        "interests": user_profile.get("interests", []),
        "milestones": [],
        "estimated_duration": "4-6 weeks",
        "difficulty_progression": "beginner → intermediate → advanced"
    }
    
    interests = user_profile.get("interests", [])
    grade_level = user_profile.get("grade_level", "high")
    
    # Create milestones based on interests and grade level
    if interests:
        for i, interest in enumerate(interests[:3]):  # Limit to 3 main interests
            milestone = {
                "week": i + 1,
                "focus": interest,
                "goals": [
                    f"Understand foundational concepts in {interest}",
                    f"Complete hands-on projects related to {interest}",
                    f"Connect {interest} to real-world applications"
                ],
                "resources": get_course_recommendations(grade_level, interest, interests),
                "assessment": f"Quiz and project on {interest} fundamentals"
            }
            learning_path["milestones"].append(milestone)
    
    # Add career-oriented milestone if we have career data
    if not career_data.empty and interests:
        relevant_careers = []
        for interest in interests:
            matching_careers = career_data[career_data['Skill'].str.contains(interest, case=False, na=False)]
            if not matching_careers.empty:
                relevant_careers.extend(matching_careers['Career'].tolist()[:2])
        
        if relevant_careers:
            career_milestone = {
                "week": len(learning_path["milestones"]) + 1,
                "focus": "Career Exploration",
                "goals": [
                    "Explore career paths related to your interests",
                    "Understand required skills for target careers",
                    "Create a career development plan"
                ],
                "resources": [
                    {"title": "Career Guide", "type": "guide", "careers": relevant_careers[:3]}
                ],
                "assessment": "Career planning worksheet"
            }
            learning_path["milestones"].append(career_milestone)
    
    return learning_path

@app.route("/")
def home():
    """Serve the chatbot interface"""
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    """Main chat endpoint"""
    try:
        data = request.json
        message = data.get("message", "")
        session_id = data.get("session_id", str(uuid.uuid4()))
        
        if not message:
            return jsonify({"error": "No message provided"}), 400
        
        # Predict emotion
        emotion_scores = predict_emotion(message)
        dominant_emotion = get_dominant_emotion(emotion_scores)
        
        # Get or create conversation session
        session = conversation_manager.get_or_create_session(session_id)
        
        # Analyze message for learning context
        response_data = {
            "session_id": session_id,
            "detected_emotion": dominant_emotion,
            "emotion_scores": emotion_scores,
            "bot_response": "",
            "recommendations": [],
            "learning_path": None
        }
        
        # Generate emotional response
        emotional_response = generate_emotional_response(dominant_emotion, message)
        
        # Check for grade level mention
        message_lower = message.lower()
        grade_keywords = {
            "elementary": ["elementary", "primary", "grade 1", "grade 2", "grade 3", "grade 4", "grade 5"],
            "middle": ["middle", "junior high", "grade 6", "grade 7", "grade 8"],
            "high": ["high school", "secondary", "grade 9", "grade 10", "grade 11", "grade 12"],
            "college": ["college", "university", "undergraduate", "bachelor"]
        }
        
        detected_grade = None
        for grade, keywords in grade_keywords.items():
            if any(keyword in message_lower for keyword in keywords):
                detected_grade = grade
                break
        
        # Check for subject mentions
        all_subjects = set()
        for subjects in GRADE_SUBJECTS.values():
            all_subjects.update([s.lower() for s in subjects])
        
        detected_subjects = [subject for subject in all_subjects if subject in message_lower]
        
        # Update user profile
        profile_updates = {}
        if detected_grade:
            profile_updates["grade_level"] = detected_grade
        if detected_subjects:
            profile_updates["interests"] = detected_subjects
        
        if profile_updates:
            conversation_manager.update_user_profile(session_id, profile_updates)
            session = conversation_manager.get_or_create_session(session_id)  # Refresh session
        
        # Generate appropriate response based on context
        if detected_grade and detected_subjects:
            # User mentioned both grade and subject - provide recommendations
            recommendations = []
            for subject in detected_subjects:
                recs = get_course_recommendations(detected_grade, subject, session["user_profile"]["interests"])
                recommendations.extend(recs)
            
            response_data["recommendations"] = recommendations
            response_text = f"{emotional_response}\n\nI see you're interested in {', '.join(detected_subjects)} at the {detected_grade} level. Here are some personalized recommendations for you!"
            
        elif "learning path" in message_lower or "study plan" in message_lower or "curriculum" in message_lower:
            # User wants a learning path
            learning_path = create_learning_path(session["user_profile"])
            response_data["learning_path"] = learning_path
            response_text = f"{emotional_response}\n\nI've created a personalized learning path for you! This plan is designed around your interests and will help you achieve your learning goals step by step."
            
        elif any(word in message_lower for word in ["sad", "stressed", "overwhelmed", "frustrated", "anxious"]):
            # User expressing emotional distress
            response_text = f"{emotional_response}\n\nI understand you're going through a challenging time. Remember that learning is a journey, and it's okay to take breaks. Would you like me to suggest some gentle learning activities or create a manageable study plan for you?"
            
        else:
            # General conversation
            response_text = f"{emotional_response}\n\nI'm here to help you with your learning journey! You can tell me your grade level and subjects you're interested in, and I'll provide personalized course recommendations. I can also create adaptive learning paths based on your interests and goals."
        
        response_data["bot_response"] = response_text
        
        # Save conversation
        conversation_manager.add_message(session_id, message, dominant_emotion, response_text)
        
        return jsonify(response_data)
        
    except Exception as e:
        logging.error(f"Error in chat endpoint: {e}")
        return jsonify({"error": "Internal server error"}), 500

@app.route("/emotion", methods=["POST"])
def emotion_only():
    """Endpoint for emotion detection only (backward compatibility)"""
    try:
        data = request.json
        if isinstance(data, str):
            data = jsonpickle.decode(data)
        
        text = data.get("text", "")
        if not text:
            return jsonify({"error": "No text provided"}), 400
        
        emotion_scores = predict_emotion(text)
        return jsonify(emotion_scores)
        
    except Exception as e:
        logging.error(f"Error in emotion endpoint: {e}")
        return jsonify({"error": "Internal server error"}), 500

@app.route("/session/<session_id>", methods=["GET"])
def get_session(session_id):
    """Get conversation session data"""
    try:
        session = conversation_manager.get_or_create_session(session_id)
        return jsonify(session)
    except Exception as e:
        logging.error(f"Error getting session: {e}")
        return jsonify({"error": "Internal server error"}), 500

@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "career_data_loaded": career_data is not None and not career_data.empty,
        "timestamp": datetime.now().isoformat()
    })

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enhanced Educational Chatbot with Emotion Recognition")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host IP address")
    parser.add_argument("--port", type=int, default=5000, help="Port number")
    parser.add_argument("--device", type=str, default="cpu", help="Device: cpu or cuda")
    parser.add_argument("--model-type", type=str, default="emoberta-base", 
                       help="Model type: emoberta-base or emoberta-large")
    
    args = parser.parse_args()
    
    # Load models and data
    load_tokenizer_model(args.model_type, args.device)
    load_career_data()
    
    app.run(host=args.host, port=args.port, debug=True)