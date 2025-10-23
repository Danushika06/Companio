"""
Enhanced Educational Chatbot with Integrated Features
Works with existing emotion recognition and adds learning recommendations
"""
import argparse
import logging
import os
import json
import uuid
import re
from datetime import datetime
from typing import Dict, List, Any
import pandas as pd
import requests

from flask import Flask, request, jsonify, render_template

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d %(levelname)s %(module)s - %(funcName)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# ---------------------- CONFIGURATION ---------------------- #
EMOTION_API_URL = "http://localhost:10006"  # Original emotion recognition service

# Enhanced emotional response system
EMOTION_RESPONSES = {
    "joy": {
        "tone": "enthusiastic",
        "phrases": ["That's wonderful!", "I'm so excited to help you!", "Great to hear your enthusiasm!"],
        "encouragement": "Your positive energy is amazing! Let's channel that into some fantastic learning opportunities.",
        "learning_suggestion": "Since you're feeling great, this is a perfect time to tackle challenging topics!"
    },
    "sadness": {
        "tone": "supportive", 
        "phrases": ["I understand this might be challenging.", "It's okay to feel this way.", "I'm here to support you through this."],
        "encouragement": "Remember, every expert was once a beginner. Let's take small steps together to build your confidence.",
        "learning_suggestion": "Let's start with something gentle and build your confidence step by step."
    },
    "anger": {
        "tone": "calm",
        "phrases": ["I can sense your frustration.", "Let's work through this together.", "It's natural to feel overwhelmed sometimes."],
        "encouragement": "Let's turn that energy into motivation! I'll help you find resources that match your pace.",
        "learning_suggestion": "Channel that energy! Sometimes a challenge is exactly what we need to grow."
    },
    "fear": {
        "tone": "reassuring",
        "phrases": ["It's completely normal to feel uncertain.", "You're not alone in this.", "Let's break this down into manageable steps."],
        "encouragement": "Fear often means you're about to learn something new. I'll be with you every step of the way.",
        "learning_suggestion": "Let's start with the basics and build a solid foundation. No pressure!"
    },
    "surprise": {
        "tone": "engaging",
        "phrases": ["That's interesting!", "I love your curiosity!", "Great question!"],
        "encouragement": "Your curiosity is your superpower! Let's explore some exciting learning paths together.",
        "learning_suggestion": "Your curiosity opens so many doors! Let's explore some fascinating topics."
    },
    "disgust": {
        "tone": "understanding",
        "phrases": ["I understand this topic might not appeal to you right now.", "Let's find a different approach.", "Everyone has different learning preferences."],
        "encouragement": "Sometimes we need to find the right angle to make things click. Let me suggest some alternative approaches.",
        "learning_suggestion": "Let's find a way to make this more interesting for you. Different approaches work for different people."
    },
    "neutral": {
        "tone": "friendly",
        "phrases": ["I'm here to help!", "Let's explore your options.", "What would you like to learn about?"],
        "encouragement": "I'm excited to help you discover new learning opportunities that match your interests!",
        "learning_suggestion": "Let's find something that sparks your interest! What subjects intrigue you?"
    }
}

# Comprehensive learning resources database
LEARNING_RESOURCES = {
    "mathematics": {
        "elementary": [
            {"title": "Khan Academy Kids Math", "url": "https://www.khanacademy.org/kids", "type": "interactive", "description": "Fun, interactive math games and lessons for young learners"},
            {"title": "Prodigy Math Game", "url": "https://www.prodigygame.com/", "type": "game", "description": "RPG-style math game that adapts to student level"},
            {"title": "Splash Learn Math", "url": "https://www.splashlearn.com/", "type": "platform", "description": "Curriculum-aligned math games and worksheets"}
        ],
        "middle": [
            {"title": "Khan Academy Algebra", "url": "https://www.khanacademy.org/math/algebra", "type": "course", "description": "Complete algebra course with practice exercises"},
            {"title": "IXL Math Practice", "url": "https://www.ixl.com/math/", "type": "practice", "description": "Adaptive math practice with detailed explanations"},
            {"title": "Brilliant Math", "url": "https://brilliant.org/courses/#math", "type": "interactive", "description": "Interactive problem-solving approach to mathematics"}
        ],
        "high": [
            {"title": "Khan Academy Calculus", "url": "https://www.khanacademy.org/math/calculus-1", "type": "course", "description": "Comprehensive calculus course with video lessons"},
            {"title": "Wolfram Alpha", "url": "https://www.wolframalpha.com/", "type": "tool", "description": "Computational knowledge engine for math problems"},
            {"title": "Paul's Online Math Notes", "url": "http://tutorial.math.lamar.edu/", "type": "reference", "description": "Detailed calculus and differential equations notes"}
        ],
        "college": [
            {"title": "MIT OpenCourseWare Mathematics", "url": "https://ocw.mit.edu/courses/mathematics/", "type": "course", "description": "Free MIT mathematics courses and materials"},
            {"title": "Coursera Mathematics", "url": "https://www.coursera.org/browse/math-and-logic", "type": "platform", "description": "University-level mathematics courses"},
            {"title": "3Blue1Brown", "url": "https://www.3blue1brown.com/", "type": "video", "description": "Beautiful visual explanations of mathematical concepts"}
        ]
    },
    "science": {
        "elementary": [
            {"title": "NASA Kids Club", "url": "https://www.nasa.gov/audience/forkids/", "type": "interactive", "description": "Space science games and activities for kids"},
            {"title": "Mystery Science", "url": "https://mysteryscience.com/", "type": "course", "description": "Open-and-go science lessons for elementary"},
            {"title": "National Geographic Kids", "url": "https://kids.nationalgeographic.com/", "type": "resource", "description": "Science facts, games, and videos for young explorers"}
        ],
        "middle": [
            {"title": "CK-12 Sciences", "url": "https://www.ck12.org/", "type": "textbook", "description": "Free online science textbooks and simulations"},
            {"title": "PhET Simulations", "url": "https://phet.colorado.edu/", "type": "simulation", "description": "Interactive science and math simulations"},
            {"title": "Crash Course Science", "url": "https://crashcourse.org/", "type": "video", "description": "Engaging video series covering various science topics"}
        ],
        "high": [
            {"title": "Khan Academy AP Sciences", "url": "https://www.khanacademy.org/science", "type": "course", "description": "AP-level biology, chemistry, and physics courses"},
            {"title": "Bozeman Science", "url": "https://www.bozemanscience.com/", "type": "video", "description": "Science videos aligned with AP curricula"},
            {"title": "ChemCollective", "url": "http://chemcollective.org/", "type": "simulation", "description": "Virtual chemistry labs and scenarios"}
        ],
        "college": [
            {"title": "MIT OpenCourseWare Science", "url": "https://ocw.mit.edu/", "type": "course", "description": "University-level science courses from MIT"},
            {"title": "Nature Education", "url": "https://www.nature.com/scitable/", "type": "resource", "description": "Peer-reviewed educational content in life sciences"},
            {"title": "edX Science Courses", "url": "https://www.edx.org/learn/science", "type": "platform", "description": "University science courses from top institutions"}
        ]
    },
    "computer science": {
        "middle": [
            {"title": "Scratch Programming", "url": "https://scratch.mit.edu/", "type": "programming", "description": "Visual programming language for beginners"},
            {"title": "Code.org", "url": "https://code.org/", "type": "course", "description": "Computer science fundamentals and Hour of Code activities"},
            {"title": "Tynker", "url": "https://www.tynker.com/", "type": "platform", "description": "Creative coding courses for kids and teens"}
        ],
        "high": [
            {"title": "Codecademy", "url": "https://www.codecademy.com/", "type": "platform", "description": "Interactive coding courses in various languages"},
            {"title": "freeCodeCamp", "url": "https://www.freecodecamp.org/", "type": "course", "description": "Full-stack web development certification programs"},
            {"title": "CS50 Harvard", "url": "https://cs50.harvard.edu/", "type": "course", "description": "Harvard's introduction to computer science"}
        ],
        "college": [
            {"title": "MIT OpenCourseWare CS", "url": "https://ocw.mit.edu/courses/electrical-engineering-and-computer-science/", "type": "course", "description": "MIT computer science and engineering courses"},
            {"title": "Coursera Computer Science", "url": "https://www.coursera.org/browse/computer-science", "type": "platform", "description": "University computer science specializations"},
            {"title": "GitHub Learning Lab", "url": "https://lab.github.com/", "type": "practical", "description": "Hands-on software development skills"}
        ]
    },
    "english": {
        "elementary": [
            {"title": "Starfall Reading", "url": "https://www.starfall.com/", "type": "reading", "description": "Phonics and reading games for early learners"},
            {"title": "Epic Books for Kids", "url": "https://www.getepic.com/", "type": "library", "description": "Digital library with thousands of children's books"},
            {"title": "Storyline Online", "url": "https://www.storylineonline.net/", "type": "video", "description": "Celebrated actors reading children's books"}
        ],
        "middle": [
            {"title": "NoRedInk Grammar", "url": "https://www.noredink.com/", "type": "practice", "description": "Personalized grammar and writing practice"},
            {"title": "Commonlit", "url": "https://www.commonlit.org/", "type": "reading", "description": "Reading passages and literacy lessons"},
            {"title": "Quill Writing Tools", "url": "https://www.quill.org/", "type": "writing", "description": "Writing and grammar activities"}
        ],
        "high": [
            {"title": "Khan Academy Reading & Language Arts", "url": "https://www.khanacademy.org/humanities/reading-comprehension", "type": "course", "description": "Reading comprehension and writing skills"},
            {"title": "Purdue OWL", "url": "https://owl.purdue.edu/", "type": "reference", "description": "Writing resources and citation guides"},
            {"title": "AP Literature Course", "url": "https://apcentral.collegeboard.org/courses/ap-english-literature-and-composition", "type": "course", "description": "College Board AP Literature resources"}
        ],
        "college": [
            {"title": "MIT Writing and Communication Center", "url": "https://cmsw.mit.edu/writing-and-communication-center/", "type": "resource", "description": "Academic writing resources"},
            {"title": "Coursera Writing Courses", "url": "https://www.coursera.org/browse/language-learning/learning-english", "type": "platform", "description": "University-level writing and communication courses"},
            {"title": "The Elements of Style", "url": "http://www.bartleby.com/141/", "type": "reference", "description": "Classic style guide for writers"}
        ]
    }
}

# Grade level mappings
GRADE_KEYWORDS = {
    "elementary": ["elementary", "primary", "grade 1", "grade 2", "grade 3", "grade 4", "grade 5", "k-5", "kindergarten"],
    "middle": ["middle", "junior high", "grade 6", "grade 7", "grade 8", "6th", "7th", "8th"],
    "high": ["high school", "secondary", "grade 9", "grade 10", "grade 11", "grade 12", "9th", "10th", "11th", "12th"],
    "college": ["college", "university", "undergraduate", "bachelor", "degree"]
}

SUBJECT_KEYWORDS = {
    "mathematics": ["math", "mathematics", "algebra", "geometry", "calculus", "statistics", "trigonometry"],
    "science": ["science", "biology", "chemistry", "physics", "earth science", "life science"],
    "computer science": ["computer science", "programming", "coding", "software", "cs", "python", "java", "javascript"],
    "english": ["english", "literature", "writing", "reading", "language arts", "grammar"]
}

app = Flask(__name__)

# Global variables
career_data = None
conversation_sessions = {}

class ConversationManager:
    def __init__(self):
        self.sessions = {}
    
    def get_session(self, session_id):
        if session_id not in self.sessions:
            self.sessions[session_id] = {
                "id": session_id,
                "created_at": datetime.now().isoformat(),
                "messages": [],
                "user_profile": {
                    "grade_level": None,
                    "interests": [],
                    "emotional_patterns": [],
                    "learning_goals": [],
                    "preferred_learning_style": None
                },
                "context": {
                    "last_emotion": "neutral",
                    "last_topic": None,
                    "engagement_level": 0.5
                }
            }
        return self.sessions[session_id]
    
    def add_message(self, session_id, user_message, detected_emotion, bot_response):
        session = self.get_session(session_id)
        message_data = {
            "timestamp": datetime.now().isoformat(),
            "user_message": user_message,
            "detected_emotion": detected_emotion,
            "bot_response": bot_response
        }
        session["messages"].append(message_data)
        session["context"]["last_emotion"] = detected_emotion
        
        # Track emotional patterns
        session["user_profile"]["emotional_patterns"].append({
            "emotion": detected_emotion,
            "timestamp": datetime.now().isoformat(),
            "message_context": user_message[:50] + "..." if len(user_message) > 50 else user_message
        })
    
    def update_profile(self, session_id, updates):
        session = self.get_session(session_id)
        for key, value in updates.items():
            if key in session["user_profile"]:
                if isinstance(session["user_profile"][key], list) and not isinstance(value, list):
                    if value not in session["user_profile"][key]:
                        session["user_profile"][key].append(value)
                elif isinstance(value, list):
                    session["user_profile"][key].extend([v for v in value if v not in session["user_profile"][key]])
                else:
                    session["user_profile"][key] = value

conversation_manager = ConversationManager()

def load_career_data():
    """Load career dataset"""
    global career_data
    try:
        career_data = pd.read_excel("Student Career Dataset/Student Career Dataset/Career Dataset.xlsx")
        logging.info(f"Loaded career dataset with {len(career_data)} entries")
        return True
    except Exception as e:
        logging.warning(f"Could not load career dataset: {e}")
        career_data = pd.DataFrame({"Career": [], "Skill": []})
        return False

def get_emotion_from_service(text):
    """Get emotion prediction from the original emotion recognition service"""
    try:
        response = requests.post(EMOTION_API_URL, 
                               json={"text": text}, 
                               timeout=5,
                               headers={'Content-Type': 'application/json'})
        if response.status_code == 200:
            emotion_scores = response.json()
            # Get the emotion with highest probability
            dominant_emotion = max(emotion_scores.items(), key=lambda x: x[1])
            return dominant_emotion[0], emotion_scores
        else:
            logging.warning(f"Emotion service returned status {response.status_code}")
            return "neutral", {"neutral": 1.0}
    except Exception as e:
        logging.warning(f"Could not connect to emotion service: {e}")
        # Fallback emotion detection using keywords
        return detect_emotion_keywords(text)

def detect_emotion_keywords(text):
    """Simple keyword-based emotion detection as fallback"""
    text_lower = text.lower()
    
    emotion_keywords = {
        "joy": ["happy", "excited", "great", "awesome", "love", "amazing", "wonderful", "fantastic"],
        "sadness": ["sad", "depressed", "disappointed", "down", "upset", "unhappy", "miserable"],
        "anger": ["angry", "frustrated", "mad", "annoyed", "irritated", "furious", "hate"],
        "fear": ["scared", "afraid", "worried", "anxious", "nervous", "terrified", "concerned"],
        "surprise": ["surprised", "shocked", "amazed", "wow", "incredible", "unbelievable"],
        "disgust": ["disgusted", "gross", "yuck", "awful", "terrible", "horrible"]
    }
    
    for emotion, keywords in emotion_keywords.items():
        if any(keyword in text_lower for keyword in keywords):
            return emotion, {emotion: 0.8, "neutral": 0.2}
    
    return "neutral", {"neutral": 1.0}

def extract_grade_and_subjects(text):
    """Extract grade level and subjects from user message"""
    text_lower = text.lower()
    
    # Detect grade level
    detected_grade = None
    for grade, keywords in GRADE_KEYWORDS.items():
        if any(keyword in text_lower for keyword in keywords):
            detected_grade = grade
            break
    
    # Detect subjects
    detected_subjects = []
    for subject, keywords in SUBJECT_KEYWORDS.items():
        if any(keyword in text_lower for keyword in keywords):
            detected_subjects.append(subject)
    
    return detected_grade, detected_subjects

def generate_emotional_response(emotion, user_context=""):
    """Generate contextual emotional response"""
    emotion_data = EMOTION_RESPONSES.get(emotion, EMOTION_RESPONSES["neutral"])
    
    import random
    phrase = random.choice(emotion_data["phrases"])
    encouragement = emotion_data["encouragement"]
    learning_suggestion = emotion_data["learning_suggestion"]
    
    return f"{phrase} {encouragement} {learning_suggestion}"

def get_learning_recommendations(grade_level, subjects, user_interests=None, emotion="neutral"):
    """Get personalized learning recommendations"""
    recommendations = []
    
    for subject in subjects:
        if subject in LEARNING_RESOURCES and grade_level in LEARNING_RESOURCES[subject]:
            subject_resources = LEARNING_RESOURCES[subject][grade_level].copy()
            
            # Filter based on emotion (easier content for negative emotions)
            if emotion in ["sadness", "fear", "anger"]:
                # Prioritize interactive and game-based learning
                subject_resources.sort(key=lambda x: x["type"] in ["interactive", "game", "video"], reverse=True)
            elif emotion == "joy":
                # Can handle more challenging content
                subject_resources.sort(key=lambda x: x["type"] in ["course", "reference"], reverse=True)
            
            recommendations.extend(subject_resources[:3])  # Limit to top 3 per subject
    
    return recommendations

def create_adaptive_learning_path(session_data):
    """Create personalized learning path based on user profile"""
    user_profile = session_data["user_profile"]
    interests = user_profile.get("interests", [])
    grade_level = user_profile.get("grade_level", "high")
    emotional_patterns = user_profile.get("emotional_patterns", [])
    
    # Analyze emotional patterns to adjust difficulty
    recent_emotions = [ep["emotion"] for ep in emotional_patterns[-5:]]  # Last 5 emotions
    positive_emotions = sum(1 for e in recent_emotions if e in ["joy", "surprise"])
    negative_emotions = sum(1 for e in recent_emotions if e in ["sadness", "anger", "fear"])
    
    difficulty_level = "balanced"
    if positive_emotions > negative_emotions:
        difficulty_level = "challenging"
    elif negative_emotions > positive_emotions:
        difficulty_level = "gentle"
    
    learning_path = {
        "path_id": str(uuid.uuid4()),
        "created_at": datetime.now().isoformat(),
        "difficulty_level": difficulty_level,
        "user_grade": grade_level,
        "focus_areas": interests[:3] if interests else ["general_skills"],
        "estimated_duration": "4-6 weeks",
        "milestones": []
    }
    
    # Create weekly milestones
    for week, subject in enumerate(interests[:4] if interests else ["study_skills"], 1):
        milestone = {
            "week": week,
            "subject": subject,
            "focus": f"Master {subject} fundamentals",
            "goals": [
                f"Understand core concepts in {subject}",
                f"Complete practice exercises",
                f"Apply knowledge to real-world scenarios"
            ],
            "resources": get_learning_recommendations(grade_level, [subject], interests),
            "assessment": f"Weekly quiz and practical project",
            "emotional_support": f"Remember to take breaks and celebrate small wins!"
        }
        learning_path["milestones"].append(milestone)
    
    # Add career exploration if we have career data
    if not career_data.empty and interests:
        career_milestone = create_career_milestone(interests, grade_level)
        if career_milestone:
            learning_path["milestones"].append(career_milestone)
    
    return learning_path

def create_career_milestone(interests, grade_level):
    """Create career exploration milestone based on interests"""
    if career_data.empty:
        return None
        
    relevant_careers = []
    for interest in interests:
        # Search for careers related to the interest
        matching_careers = career_data[
            career_data['Skill'].str.contains(interest, case=False, na=False) |
            career_data['Career'].str.contains(interest, case=False, na=False)
        ]
        if not matching_careers.empty:
            relevant_careers.extend(matching_careers['Career'].unique().tolist()[:2])
    
    if not relevant_careers:
        return None
    
    return {
        "week": "final",
        "subject": "career_exploration",
        "focus": "Explore Career Pathways",
        "goals": [
            "Research careers related to your interests",
            "Understand educational requirements",
            "Create a career action plan"
        ],
        "careers": relevant_careers[:3],
        "resources": [
            {
                "title": "Career Research Worksheet",
                "type": "worksheet",
                "description": "Structured template for exploring career options"
            },
            {
                "title": "LinkedIn Learning Career Path",
                "url": "https://www.linkedin.com/learning/",
                "type": "platform",
                "description": "Professional skills development"
            }
        ],
        "assessment": "Career presentation or portfolio"
    }

@app.route("/")
def home():
    """Serve the main chatbot interface"""
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    """Enhanced chat endpoint with emotion awareness and learning recommendations"""
    try:
        data = request.json
        message = data.get("message", "").strip()
        session_id = data.get("session_id", str(uuid.uuid4()))
        
        if not message:
            return jsonify({"error": "Message is required"}), 400
        
        # Get emotion from service
        detected_emotion, emotion_scores = get_emotion_from_service(message)
        
        # Extract learning context
        grade_level, subjects = extract_grade_and_subjects(message)
        
        # Get or create session
        session = conversation_manager.get_session(session_id)
        
        # Update user profile with detected information
        profile_updates = {}
        if grade_level:
            profile_updates["grade_level"] = grade_level
        if subjects:
            profile_updates["interests"] = subjects
        
        if profile_updates:
            conversation_manager.update_profile(session_id, profile_updates)
            session = conversation_manager.get_session(session_id)  # Refresh
        
        # Generate emotional response
        emotional_response = generate_emotional_response(detected_emotion, message)
        
        # Prepare response data
        response_data = {
            "session_id": session_id,
            "detected_emotion": detected_emotion,
            "emotion_confidence": emotion_scores.get(detected_emotion, 0),
            "emotion_scores": emotion_scores,
            "recommendations": [],
            "learning_path": None,
            "bot_response": ""
        }
        
        # Generate appropriate response based on context
        message_lower = message.lower()
        
        if grade_level and subjects:
            # User provided both grade and subjects
            recommendations = get_learning_recommendations(
                grade_level, subjects, 
                session["user_profile"]["interests"],
                detected_emotion
            )
            response_data["recommendations"] = recommendations
            
            subject_list = ", ".join(subjects)
            response_text = f"{emotional_response}\n\nPerfect! I can see you're interested in {subject_list} at the {grade_level} level. Here are some personalized resources that match your current mood and learning needs!"
            
        elif any(keyword in message_lower for keyword in ["learning path", "study plan", "curriculum", "roadmap"]):
            # User wants a learning path
            learning_path = create_adaptive_learning_path(session)
            response_data["learning_path"] = learning_path
            response_text = f"{emotional_response}\n\nI've created a personalized learning path just for you! This plan adapts to your emotional state and learning preferences. It's designed to be {learning_path['difficulty_level']} based on how you've been feeling."
            
        elif any(keyword in message_lower for keyword in ["career", "job", "profession", "future"]):
            # User asking about careers
            if session["user_profile"]["interests"]:
                career_milestone = create_career_milestone(session["user_profile"]["interests"], session["user_profile"]["grade_level"] or "high")
                if career_milestone:
                    response_data["career_info"] = career_milestone
                    response_text = f"{emotional_response}\n\nBased on your interests in {', '.join(session['user_profile']['interests'])}, here are some career paths to explore! I've found some exciting opportunities that align with what you love."
                else:
                    response_text = f"{emotional_response}\n\nI'd love to help you explore careers! Could you tell me what subjects or activities you're most interested in?"
            else:
                response_text = f"{emotional_response}\n\nCareer exploration is exciting! To give you the best recommendations, could you share what subjects or activities interest you most?"
                
        elif detected_emotion in ["sadness", "fear", "anger"]:
            # Emotional support mode
            response_text = f"{emotional_response}\n\nI understand you're going through a tough time. Learning can actually be therapeutic! Would you like me to suggest some gentle, engaging activities to help boost your mood? Or would you prefer to talk about what's bothering you?"
            
        elif "help" in message_lower:
            # General help request
            response_text = f"{emotional_response}\n\nI'm here to help you with your learning journey! I can:\n\n🎭 Understand how you're feeling and adapt my responses\n📚 Recommend courses based on your grade level and interests\n🗺️ Create personalized learning paths\n💼 Suggest career paths based on your interests\n\nJust tell me your grade level and what subjects interest you!"
            
        else:
            # General conversation
            response_text = f"{emotional_response}\n\nI'm Companio, your emotional learning assistant! I can help you find the perfect learning resources based on how you're feeling and what you want to learn. Tell me your grade level and subjects you're interested in, and I'll create a personalized experience just for you!"
        
        response_data["bot_response"] = response_text
        
        # Save conversation
        conversation_manager.add_message(session_id, message, detected_emotion, response_text)
        
        return jsonify(response_data)
        
    except Exception as e:
        logging.error(f"Error in chat endpoint: {e}")
        return jsonify({
            "error": "I'm having some technical difficulties. Please try again!",
            "bot_response": "I apologize, but I'm experiencing some technical issues right now. Please try sending your message again!"
        }), 500

@app.route("/session/<session_id>", methods=["GET"])
def get_session_info(session_id):
    """Get session information"""
    try:
        session = conversation_manager.get_session(session_id)
        return jsonify(session)
    except Exception as e:
        logging.error(f"Error getting session: {e}")
        return jsonify({"error": "Session not found"}), 404

@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint"""
    emotion_service_status = "unknown"
    try:
        response = requests.get(f"{EMOTION_API_URL.replace(':10006', ':10006')}/health", timeout=2)
        emotion_service_status = "connected" if response.status_code == 200 else "error"
    except:
        emotion_service_status = "disconnected"
    
    return jsonify({
        "status": "healthy",
        "emotion_service": emotion_service_status,
        "career_data_loaded": not career_data.empty if career_data is not None else False,
        "active_sessions": len(conversation_manager.sessions),
        "timestamp": datetime.now().isoformat()
    })

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Enhanced Educational Chatbot")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host IP address")
    parser.add_argument("--port", type=int, default=5000, help="Port number")
    parser.add_argument("--emotion-service-url", type=str, default="http://localhost:10006", 
                       help="URL of the emotion recognition service")
    
    args = parser.parse_args()
    
    # Update emotion service URL
    EMOTION_API_URL = args.emotion_service_url
    
    # Load career data
    career_loaded = load_career_data()
    if career_loaded:
        logging.info("Career data loaded successfully")
    else:
        logging.warning("Running without career data")
    
    logging.info(f"Starting Enhanced Educational Chatbot on {args.host}:{args.port}")
    logging.info(f"Emotion service URL: {EMOTION_API_URL}")
    
    app.run(host=args.host, port=args.port, debug=False)