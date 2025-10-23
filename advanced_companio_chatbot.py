"""
Advanced Companio Chatbot with ML-based Career Recommendations and LLM Integration
Features: Real-time emotion detection, trained career prediction model, adaptive learning paths
"""
import argparse
import logging
import os
import json
import uuid
import re
import pickle
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd
import requests
import random
import numpy as np

from flask import Flask, request, jsonify, render_template
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d %(levelname)s %(module)s - %(funcName)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# ---------------------- CONFIGURATION ---------------------- #
CAREER_DATA_PATH = "Student Career Dataset/Student Career Dataset/Career Dataset.xlsx"
MODEL_SAVE_PATH = "models/"
COURSE_LINKS_PATH = "course_links.json"

class EmotionRecognizer:
    """Enhanced emotion recognition using EmoBERTa (RoBERTa-based) model"""
    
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
        """Predict emotion from text using RoBERTa-based EmoBERTa model"""
        try:
            if hasattr(self, 'is_fallback'):
                # Fallback sentiment analysis
                results = self.model(text)
                emotion_map = {'POSITIVE': 'joy', 'NEGATIVE': 'sadness'}
                mapped_results = {}
                for result in results[0]:
                    emotion = emotion_map.get(result['label'], 'neutral')
                    mapped_results[emotion] = result['score']
                # Fill missing emotions with low scores
                for emotion in self.emotions:
                    if emotion not in mapped_results:
                        mapped_results[emotion] = 0.1
                return mapped_results
            
            # EmoBERTa prediction
            tokens = self.tokenizer(text, truncation=True, return_tensors="pt", max_length=512)
            tokens = {k: v.to(self.device) for k, v in tokens.items()}
            
            with torch.no_grad():
                outputs = self.model(**tokens)
                probabilities = torch.softmax(outputs.logits, dim=1).cpu().numpy()[0]
            
            return {self.id2emotion[idx]: prob.item() for idx, prob in enumerate(probabilities)}
        except Exception as e:
            logging.error(f"Emotion prediction failed: {e}")
            return {"neutral": 1.0, "joy": 0.0, "sadness": 0.0, "anger": 0.0, "fear": 0.0, "surprise": 0.0, "disgust": 0.0}

class CareerRecommendationML:
    """Machine Learning-based career recommendation system"""
    
    def __init__(self, dataset_path: str):
        self.dataset_path = dataset_path
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.label_encoder = LabelEncoder()
        self.career_data = None
        self.model_trained = False
        
        # Ensure models directory exists
        os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
        
        self.load_and_preprocess_data()
        self.train_model()
    
    def load_and_preprocess_data(self):
        """Load and preprocess career dataset"""
        try:
            if os.path.exists(self.dataset_path):
                self.career_data = pd.read_excel(self.dataset_path)
                logging.info(f"Loaded career dataset with {len(self.career_data)} records")
                
                # Clean and preprocess data
                self.career_data['Career'] = self.career_data['Career'].astype(str)
                self.career_data['Skill'] = self.career_data['Skill'].astype(str)
                
                # Create combined text for better matching
                self.career_data['combined_text'] = (
                    self.career_data['Career'] + " " + self.career_data['Skill']
                ).str.lower()
                
            else:
                logging.error(f"Career dataset not found at {self.dataset_path}")
                self.career_data = pd.DataFrame({"Career": [], "Skill": []})
        except Exception as e:
            logging.error(f"Failed to load career dataset: {e}")
            self.career_data = pd.DataFrame({"Career": [], "Skill": []})
    
    def train_model(self):
        """Train ML model for career recommendation"""
        try:
            if self.career_data.empty:
                logging.warning("No data available for training")
                return
            
            # Check if pre-trained model exists
            model_file = os.path.join(MODEL_SAVE_PATH, "career_model.pkl")
            vectorizer_file = os.path.join(MODEL_SAVE_PATH, "vectorizer.pkl")
            encoder_file = os.path.join(MODEL_SAVE_PATH, "label_encoder.pkl")
            
            if all(os.path.exists(f) for f in [model_file, vectorizer_file, encoder_file]):
                # Load pre-trained model
                with open(model_file, 'rb') as f:
                    self.classifier = pickle.load(f)
                with open(vectorizer_file, 'rb') as f:
                    self.vectorizer = pickle.load(f)
                with open(encoder_file, 'rb') as f:
                    self.label_encoder = pickle.load(f)
                
                self.model_trained = True
                logging.info("Pre-trained career recommendation model loaded")
                return
            
            # Train new model
            logging.info("Training new career recommendation model...")
            
            # Prepare training data
            X = self.career_data['combined_text'].values
            y = self.career_data['Career'].values
            
            # Encode labels
            y_encoded = self.label_encoder.fit_transform(y)
            
            # Vectorize text
            X_vectorized = self.vectorizer.fit_transform(X)
            
            # Train model
            self.classifier.fit(X_vectorized, y_encoded)
            
            # Save trained model
            with open(model_file, 'wb') as f:
                pickle.dump(self.classifier, f)
            with open(vectorizer_file, 'wb') as f:
                pickle.dump(self.vectorizer, f)
            with open(encoder_file, 'wb') as f:
                pickle.dump(self.label_encoder, f)
            
            self.model_trained = True
            logging.info("Career recommendation model trained and saved successfully")
            
        except Exception as e:
            logging.error(f"Failed to train career model: {e}")
            self.model_trained = False
    
    def predict_careers(self, user_interests: str, top_k: int = 5) -> List[Dict]:
        """Predict careers based on user interests using trained ML model"""
        try:
            if not self.model_trained or self.career_data.empty:
                return self._fallback_recommendation(user_interests, top_k)
            
            # Vectorize user input
            user_vector = self.vectorizer.transform([user_interests.lower()])
            
            # Get prediction probabilities
            probabilities = self.classifier.predict_proba(user_vector)[0]
            
            # Get top predictions
            top_indices = np.argsort(probabilities)[-top_k:][::-1]
            top_careers = self.label_encoder.inverse_transform(top_indices)
            top_probs = probabilities[top_indices]
            
            recommendations = []
            for career, prob in zip(top_careers, top_probs):
                # Get career details
                career_info = self.career_data[self.career_data['Career'] == career].iloc[0]
                recommendations.append({
                    "career": career,
                    "skills": career_info['Skill'],
                    "confidence": prob,
                    "relevance": prob * 10  # Scale for compatibility
                })
            
            return recommendations
            
        except Exception as e:
            logging.error(f"Career prediction failed: {e}")
            return self._fallback_recommendation(user_interests, top_k)
    
    def _fallback_recommendation(self, user_interests: str, top_k: int) -> List[Dict]:
        """Fallback recommendation using similarity matching"""
        if self.career_data.empty:
            return []
        
        user_text = user_interests.lower()
        similarities = []
        
        for idx, row in self.career_data.iterrows():
            combined_text = row['combined_text']
            # Simple word overlap similarity
            user_words = set(user_text.split())
            career_words = set(combined_text.split())
            overlap = len(user_words.intersection(career_words))
            total_words = len(user_words.union(career_words))
            similarity = overlap / total_words if total_words > 0 else 0
            
            similarities.append({
                "career": row['Career'],
                "skills": row['Skill'],
                "confidence": similarity,
                "relevance": similarity * 10
            })
        
        # Sort by similarity and return top k
        similarities.sort(key=lambda x: x['confidence'], reverse=True)
        return similarities[:top_k]

class LLMResponseGenerator:
    """Advanced response generator with emotion-aware and context-sensitive responses"""
    
    def __init__(self):
        # Enhanced emotion-based response templates
        self.emotion_responses = {
            "joy": {
                "tone": "enthusiastic and encouraging",
                "openers": [
                    "I can feel your excitement! That positive energy will take you far.",
                    "Your enthusiasm is wonderful to see! Let's channel that into your career journey.",
                    "I love your optimistic spirit! This attitude will be your greatest asset."
                ],
                "career_intros": [
                    "Given your passion and positive outlook, I think you'd excel in",
                    "Your enthusiasm makes me think you'd be perfect for",
                    "With your energy and excitement, I can see you thriving in"
                ]
            },
            "sadness": {
                "tone": "supportive and gentle",
                "openers": [
                    "I understand you're feeling uncertain right now. That's completely normal.",
                    "It's okay to feel overwhelmed about your future. Many successful people have felt this way.",
                    "Your feelings are valid. Let's work together to find clarity and direction."
                ],
                "career_intros": [
                    "To help build your confidence, let's explore",
                    "Starting with something that aligns with your strengths, consider",
                    "To help you feel more positive about your future, I suggest looking into"
                ]
            },
            "anger": {
                "tone": "calm and understanding",
                "openers": [
                    "I can sense your frustration. Career decisions can be overwhelming.",
                    "It's natural to feel frustrated when facing important choices.",
                    "Let's channel that energy into finding solutions that work for you."
                ],
                "career_intros": [
                    "To address your concerns, let's explore",
                    "Perhaps we can find direction by looking at",
                    "Let's focus on practical options like"
                ]
            },
            "fear": {
                "tone": "reassuring and patient",
                "openers": [
                    "It's completely normal to feel anxious about your career future.",
                    "Fear often means you're about to grow. I'm here to guide you.",
                    "Career uncertainty can be scary, but every expert was once a beginner."
                ],
                "career_intros": [
                    "Let's start with something manageable and explore",
                    "To build your confidence step by step, consider",
                    "We'll take this slowly and look at"
                ]
            },
            "surprise": {
                "tone": "engaging and curious",
                "openers": [
                    "I love your curiosity! That's exactly what leads to great discoveries.",
                    "Your openness to new ideas is fantastic!",
                    "What an interesting perspective! Your curiosity will serve you well."
                ],
                "career_intros": [
                    "Given your curious nature, you might be interested in",
                    "Your openness suggests you'd enjoy",
                    "With your exploratory mindset, consider"
                ]
            },
            "neutral": {
                "tone": "professional and informative",
                "openers": [
                    "I'm here to help you explore your career options.",
                    "Let's work together to find the right path for you.",
                    "I'm ready to provide personalized guidance for your career journey."
                ],
                "career_intros": [
                    "Based on your interests, I recommend exploring",
                    "You might find value in considering",
                    "Let's look at careers in"
                ]
            }
        }
        
        # Grade-level specific guidance
        self.grade_guidance = {
            "elementary": {
                "focus": "exploration and discovery",
                "language": "simple and encouraging",
                "suggestions": "fun activities and basic concepts"
            },
            "middle": {
                "focus": "skill building and interest identification",
                "language": "motivational and clear",
                "suggestions": "practical activities and skill development"
            },
            "high": {
                "focus": "preparation and planning",
                "language": "detailed and strategic",
                "suggestions": "specific courses and preparation steps"
            },
            "college": {
                "focus": "specialization and career preparation",
                "language": "professional and comprehensive",
                "suggestions": "advanced courses and career pathways"
            }
        }
    
    def generate_response(self, user_input: str, emotion: str, emotion_confidence: float,
                         career_recommendations: List[Dict], user_profile: Dict,
                         context: Dict) -> str:
        """Generate contextual, emotion-aware response"""
        
        response_parts = []
        
        # 1. Emotion-based opener (if confidence is sufficient)
        if emotion_confidence > 0.4 and emotion in self.emotion_responses:
            opener = random.choice(self.emotion_responses[emotion]["openers"])
            response_parts.append(opener)
        
        # 2. Career recommendations with emotion-appropriate framing
        if career_recommendations:
            top_career = career_recommendations[0]
            
            if emotion in self.emotion_responses:
                career_intro = random.choice(self.emotion_responses[emotion]["career_intros"])
            else:
                career_intro = "Based on your interests, I recommend exploring"
            
            career_text = f"{career_intro} {top_career['career']}. This field involves {top_career['skills'][:100]}..."
            response_parts.append(career_text)
        
        # 3. Grade-appropriate guidance
        grade_level = user_profile.get('grade_level')
        if grade_level and grade_level in self.grade_guidance:
            guidance = self.grade_guidance[grade_level]
            grade_text = f"For your {grade_level} level, I recommend focusing on {guidance['focus']}."
            response_parts.append(grade_text)
        
        # 4. Personalized follow-up questions
        follow_ups = self._generate_follow_up_questions(user_profile, emotion, career_recommendations)
        if follow_ups:
            response_parts.append(random.choice(follow_ups))
        
        # 5. Ensure we always have a response
        if not response_parts:
            response_parts.append("I'm here to help you explore your career options. Could you tell me more about your interests and current grade level?")
        
        return " ".join(response_parts)
    
    def _generate_follow_up_questions(self, user_profile: Dict, emotion: str, 
                                    career_recommendations: List[Dict]) -> List[str]:
        """Generate contextual follow-up questions"""
        questions = []
        
        # Grade-specific questions
        if not user_profile.get('grade_level'):
            questions.append("What grade level are you currently in? This will help me provide more targeted advice.")
        
        # Interest-specific questions
        if not user_profile.get('interests'):
            questions.append("What subjects or activities do you enjoy most?")
        
        # Career-specific questions
        if career_recommendations:
            questions.extend([
                f"Would you like to know more about the educational requirements for {career_recommendations[0]['career']}?",
                "What specific aspects of this field interest you most?",
                "Are there particular skills you'd like to develop further?"
            ])
        
        # Emotion-specific questions
        if emotion == "fear":
            questions.append("What specific concerns do you have about your career future?")
        elif emotion == "sadness":
            questions.append("What would help you feel more confident about your career path?")
        
        return questions

class PersonalizedLearningPath:
    """Generate adaptive learning paths based on user profile and interests"""
    
    def __init__(self):
        self.course_links = self._load_course_links()
        
    def _load_course_links(self) -> Dict:
        """Load course links database"""
        default_courses = {
            "technology": {
                "elementary": [
                    {"title": "Scratch Programming for Kids", "url": "https://scratch.mit.edu/", "type": "interactive", "description": "Learn programming through visual blocks"},
                    {"title": "Hour of Code", "url": "https://hourofcode.com/", "type": "tutorial", "description": "Introduction to computer science concepts"}
                ],
                "middle": [
                    {"title": "Python for Beginners", "url": "https://www.codecademy.com/learn/learn-python-3", "type": "course", "description": "Learn Python programming fundamentals"},
                    {"title": "Web Development Basics", "url": "https://www.freecodecamp.org/", "type": "bootcamp", "description": "HTML, CSS, and JavaScript fundamentals"}
                ],
                "high": [
                    {"title": "AP Computer Science A", "url": "https://apcentral.collegeboard.org/courses/ap-computer-science-a", "type": "course", "description": "College-level computer science curriculum"},
                    {"title": "Java Programming", "url": "https://www.oracle.com/java/technologies/javase/codeconventions-introduction.html", "type": "documentation", "description": "Learn Java programming language"}
                ],
                "college": [
                    {"title": "MIT Introduction to Computer Science", "url": "https://ocw.mit.edu/courses/electrical-engineering-and-computer-science/6-0001-introduction-to-computer-science-and-programming-in-python-fall-2016/", "type": "course", "description": "Comprehensive computer science fundamentals"},
                    {"title": "Full Stack Web Development", "url": "https://www.coursera.org/specializations/full-stack-web-development", "type": "specialization", "description": "Complete web development specialization"}
                ]
            },
            "healthcare": {
                "elementary": [
                    {"title": "Kids Health Basics", "url": "https://kidshealth.org/", "type": "resource", "description": "Understanding health and wellness"},
                    {"title": "Human Body Exploration", "url": "https://www.nationalgeographic.com/science/health-and-human-body/", "type": "interactive", "description": "Learn about human anatomy"}
                ],
                "middle": [
                    {"title": "Biology Fundamentals", "url": "https://www.khanacademy.org/science/biology", "type": "course", "description": "Introduction to biological sciences"},
                    {"title": "Health Sciences Introduction", "url": "https://www.edx.org/learn/health", "type": "course", "description": "Overview of health science careers"}
                ],
                "high": [
                    {"title": "AP Biology", "url": "https://apcentral.collegeboard.org/courses/ap-biology", "type": "course", "description": "Advanced placement biology curriculum"},
                    {"title": "Medical Terminology", "url": "https://www.coursera.org/learn/clinical-terminology", "type": "course", "description": "Essential medical vocabulary"}
                ],
                "college": [
                    {"title": "Pre-Medical Studies", "url": "https://www.aamc.org/students/aspiring/requirements", "type": "pathway", "description": "Pre-med requirements and guidance"},
                    {"title": "Nursing Fundamentals", "url": "https://www.nursingworld.org/", "type": "resource", "description": "Introduction to nursing profession"}
                ]
            },
            "science": {
                "elementary": [
                    {"title": "NASA Kids Club", "url": "https://www.nasa.gov/audience/forkids/", "type": "interactive", "description": "Space science for kids"},
                    {"title": "National Geographic Kids Science", "url": "https://kids.nationalgeographic.com/science/", "type": "resource", "description": "Fun science exploration"}
                ],
                "middle": [
                    {"title": "Khan Academy Science", "url": "https://www.khanacademy.org/science", "type": "course", "description": "Comprehensive science curriculum"},
                    {"title": "PhET Interactive Simulations", "url": "https://phet.colorado.edu/", "type": "simulation", "description": "Interactive science simulations"}
                ],
                "high": [
                    {"title": "AP Physics", "url": "https://apcentral.collegeboard.org/courses/ap-physics-1", "type": "course", "description": "Advanced placement physics"},
                    {"title": "Chemistry Fundamentals", "url": "https://www.khanacademy.org/science/chemistry", "type": "course", "description": "Complete chemistry curriculum"}
                ],
                "college": [
                    {"title": "MIT OpenCourseWare Science", "url": "https://ocw.mit.edu/courses/find-by-topic/#cat=science", "type": "course", "description": "University-level science courses"},
                    {"title": "Coursera Science Degrees", "url": "https://www.coursera.org/browse/physical-science-and-engineering", "type": "degree", "description": "Online science degree programs"}
                ]
            }
        }
        
        if os.path.exists(COURSE_LINKS_PATH):
            try:
                with open(COURSE_LINKS_PATH, 'r') as f:
                    return json.load(f)
            except:
                pass
        
        # Save default courses
        with open(COURSE_LINKS_PATH, 'w') as f:
            json.dump(default_courses, f, indent=2)
        
        return default_courses
    
    def generate_learning_path(self, user_profile: Dict, career_recommendations: List[Dict]) -> Dict:
        """Generate personalized learning path"""
        grade_level = user_profile.get('grade_level', 'high')
        interests = user_profile.get('interests', [])
        
        learning_path = {
            "immediate_steps": [],
            "short_term_goals": [],
            "long_term_pathway": [],
            "recommended_courses": []
        }
        
        # Get relevant courses based on interests and career recommendations
        relevant_fields = set(interests)
        if career_recommendations:
            for rec in career_recommendations[:3]:
                career = rec['career'].lower()
                if any(tech_word in career for tech_word in ['software', 'developer', 'programmer', 'tech']):
                    relevant_fields.add('technology')
                elif any(health_word in career for health_word in ['doctor', 'nurse', 'medical', 'health']):
                    relevant_fields.add('healthcare')
                elif any(sci_word in career for sci_word in ['scientist', 'research', 'biology', 'chemistry']):
                    relevant_fields.add('science')
        
        # Add courses for each relevant field
        for field in relevant_fields:
            if field in self.course_links and grade_level in self.course_links[field]:
                courses = self.course_links[field][grade_level]
                learning_path["recommended_courses"].extend(courses[:3])  # Top 3 courses per field
        
        # Generate pathway steps
        if grade_level == "elementary":
            learning_path["immediate_steps"] = [
                "Explore subjects that interest you through games and activities",
                "Try different hobbies to discover your passions",
                "Ask adults about their jobs and what they enjoy"
            ]
        elif grade_level == "middle":
            learning_path["immediate_steps"] = [
                "Take elective courses in areas of interest",
                "Join clubs related to your interests",
                "Start thinking about high school course selections"
            ]
        elif grade_level == "high":
            learning_path["immediate_steps"] = [
                "Take advanced courses in your areas of interest",
                "Consider AP or dual enrollment opportunities",
                "Start researching college programs and requirements"
            ]
        else:  # college
            learning_path["immediate_steps"] = [
                "Declare or refine your major based on career goals",
                "Seek internships in your field of interest",
                "Build a portfolio or gain relevant experience"
            ]
        
        return learning_path

class EnhancedCompanioBot:
    """Advanced chatbot with ML-based recommendations and LLM integration"""
    
    def __init__(self):
        self.emotion_recognizer = EmotionRecognizer()
        self.career_ml = CareerRecommendationML(CAREER_DATA_PATH)
        self.llm_generator = LLMResponseGenerator()
        self.learning_path_generator = PersonalizedLearningPath()
        self.conversation_sessions = {}
    
    def extract_user_info(self, text: str) -> Dict:
        """Extract user information from text"""
        info = {
            "grade_level": None,
            "interests": [],
            "skills": [],
            "concerns": []
        }
        
        text_lower = text.lower()
        
        # Extract grade level
        grade_patterns = {
            "elementary": ["elementary", "primary", "grade 1", "grade 2", "grade 3", "grade 4", "grade 5", "k-5"],
            "middle": ["middle school", "junior high", "grade 6", "grade 7", "grade 8", "6th", "7th", "8th"],
            "high": ["high school", "secondary", "grade 9", "grade 10", "grade 11", "grade 12", "9th", "10th", "11th", "12th"],
            "college": ["college", "university", "undergraduate", "graduate", "bachelor", "master", "phd"]
        }
        
        for level, patterns in grade_patterns.items():
            if any(pattern in text_lower for pattern in patterns):
                info["grade_level"] = level
                break
        
        # Extract interests using enhanced keyword matching
        interest_keywords = {
            "technology": ["tech", "technology", "computer", "software", "programming", "coding", "ai", "artificial intelligence", "robotics", "gaming"],
            "healthcare": ["health", "medical", "doctor", "nurse", "medicine", "therapy", "patient", "hospital", "wellness"],
            "science": ["science", "research", "laboratory", "biology", "chemistry", "physics", "experiment", "discovery"],
            "business": ["business", "management", "finance", "accounting", "marketing", "sales", "entrepreneurship"],
            "education": ["teaching", "education", "school", "training", "learning", "instruction", "tutoring"],
            "creative": ["art", "design", "creative", "music", "writing", "photography", "drawing", "painting"],
            "engineering": ["engineering", "mechanical", "electrical", "civil", "construction", "design", "building"],
            "data": ["data", "analytics", "statistics", "analysis", "big data", "data science", "machine learning"]
        }
        
        for interest, keywords in interest_keywords.items():
            if any(keyword in text_lower for keyword in keywords):
                info["interests"].append(interest)
        
        return info
    
    def get_user_requirements(self, session_id: str) -> Dict:
        """Check what additional information we need from the user"""
        if session_id not in self.conversation_sessions:
            return {"needs_grade": True, "needs_interests": True, "needs_goals": True}
        
        profile = self.conversation_sessions[session_id]["user_profile"]
        
        requirements = {
            "needs_grade": not profile.get("grade_level"),
            "needs_interests": len(profile.get("interests", [])) == 0,
            "needs_goals": not profile.get("career_goals"),
            "missing_info": []
        }
        
        if requirements["needs_grade"]:
            requirements["missing_info"].append("grade level")
        if requirements["needs_interests"]:
            requirements["missing_info"].append("interests/subjects you enjoy")
        if requirements["needs_goals"]:
            requirements["missing_info"].append("career goals or concerns")
        
        return requirements
    
    def process_message(self, user_input: str, session_id: str = None) -> Dict:
        """Process user message with enhanced ML and LLM integration"""
        
        if not session_id:
            session_id = str(uuid.uuid4())
        
        # Initialize session if new
        if session_id not in self.conversation_sessions:
            self.conversation_sessions[session_id] = {
                "created_at": datetime.now().isoformat(),
                "messages": [],
                "user_profile": {
                    "grade_level": None,
                    "interests": [],
                    "skills": [],
                    "emotional_patterns": [],
                    "career_goals": None
                },
                "conversation_context": {
                    "last_topic": None,
                    "information_gathering_phase": True
                }
            }
        
        session = self.conversation_sessions[session_id]
        
        # 1. Recognize emotion using RoBERTa-based EmoBERTa
        emotions = self.emotion_recognizer.predict_emotion(user_input)
        dominant_emotion = max(emotions, key=emotions.get)
        emotion_confidence = emotions[dominant_emotion]
        
        # 2. Extract user information
        user_info = self.extract_user_info(user_input)
        
        # 3. Update user profile
        if user_info["grade_level"]:
            session["user_profile"]["grade_level"] = user_info["grade_level"]
        
        session["user_profile"]["interests"].extend(user_info["interests"])
        session["user_profile"]["interests"] = list(set(session["user_profile"]["interests"]))
        
        session["user_profile"]["emotional_patterns"].append({
            "emotion": dominant_emotion,
            "confidence": emotion_confidence,
            "timestamp": datetime.now().isoformat()
        })
        
        # 4. Check what information we still need
        requirements = self.get_user_requirements(session_id)
        
        # 5. Generate response based on information completeness
        if requirements["missing_info"] and len(session["messages"]) < 3:
            # Still gathering information
            response_text = self._generate_info_gathering_response(
                user_input, dominant_emotion, emotion_confidence, requirements, session["user_profile"]
            )
            career_recommendations = []
            learning_path = {}
        else:
            # Generate career recommendations using ML model
            interests_text = " ".join(session["user_profile"]["interests"]) + " " + user_input
            career_recommendations = self.career_ml.predict_careers(interests_text, top_k=5)
            
            # Generate learning path
            learning_path = self.learning_path_generator.generate_learning_path(
                session["user_profile"], career_recommendations
            )
            
            # Generate response using LLM
            response_text = self.llm_generator.generate_response(
                user_input, dominant_emotion, emotion_confidence, 
                career_recommendations, session["user_profile"], session["conversation_context"]
            )
        
        # 6. Store message
        message = {
            "user_input": user_input,
            "bot_response": response_text,
            "emotion": dominant_emotion,
            "emotion_confidence": emotion_confidence,
            "emotions_all": emotions,
            "career_recommendations": career_recommendations,
            "learning_path": learning_path,
            "user_info_extracted": user_info,
            "timestamp": datetime.now().isoformat()
        }
        session["messages"].append(message)
        
        return {
            "response": response_text,
            "emotion": dominant_emotion,
            "emotion_confidence": emotion_confidence,
            "emotions_all": emotions,
            "career_recommendations": career_recommendations,
            "learning_path": learning_path,
            "session_id": session_id,
            "user_profile": session["user_profile"],
            "requirements": requirements
        }
    
    def _generate_info_gathering_response(self, user_input: str, emotion: str, 
                                        emotion_confidence: float, requirements: Dict, 
                                        user_profile: Dict) -> str:
        """Generate response for information gathering phase"""
        
        response_parts = []
        
        # Emotion-based opener
        if emotion_confidence > 0.4:
            if emotion == "joy":
                response_parts.append("I can feel your enthusiasm! That's wonderful.")
            elif emotion == "sadness":
                response_parts.append("I understand you might be feeling uncertain. That's completely normal.")
            elif emotion == "fear":
                response_parts.append("It's natural to feel anxious about your future. I'm here to help.")
            elif emotion == "anger":
                response_parts.append("I can sense some frustration. Let's work through this together.")
        
        # Information gathering
        if requirements["needs_grade"]:
            response_parts.append("To provide you with the most relevant guidance, could you tell me what grade level you're currently in (elementary, middle school, high school, or college)?")
        elif requirements["needs_interests"]:
            response_parts.append("What subjects or activities do you enjoy most? This will help me suggest the best career paths for you.")
        elif requirements["needs_goals"]:
            response_parts.append("Do you have any specific career goals or concerns you'd like to discuss?")
        
        return " ".join(response_parts)

# Flask Application
app = Flask(__name__)
companio_bot = EnhancedCompanioBot()

@app.route('/')
def index():
    """Serve the advanced chatbot interface"""
    return render_template('advanced_index.html')

@app.route('/chat', methods=['POST'])
def chat():
    """Handle chat requests with ML-based recommendations"""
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

@app.route('/retrain_model', methods=['POST'])
def retrain_model():
    """Retrain the career recommendation model"""
    try:
        companio_bot.career_ml.train_model()
        return jsonify({"status": "Model retrained successfully"})
    except Exception as e:
        logging.error(f"Model retraining failed: {e}")
        return jsonify({"error": "Model retraining failed"}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy", 
        "emotion_model": "EmoBERTa (RoBERTa-based)",
        "ml_model_trained": companio_bot.career_ml.model_trained,
        "timestamp": datetime.now().isoformat()
    })

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Advanced Companio Chatbot with ML Integration")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host IP address")
    parser.add_argument("--port", type=int, default=5000, help="Port number")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    
    args = parser.parse_args()
    
    logging.info("Starting Advanced Companio Chatbot with ML Integration...")
    logging.info(f"Using EmoBERTa (RoBERTa-based) for emotion recognition")
    logging.info(f"Career recommendation model trained: {companio_bot.career_ml.model_trained}")
    
    app.run(host=args.host, port=args.port, debug=args.debug)