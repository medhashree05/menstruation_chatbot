import streamlit as st
import os
import pandas as pd
import numpy as np
import faiss
import pickle 
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from dotenv import load_dotenv
import hashlib 
import re
import firebase_admin
from firebase_admin import credentials, firestore, auth
import pyrebase
from datetime import datetime
import time
import json
import threading
from flask import Flask, request, jsonify 
from flask_cors import CORS
import jwt
from functools import wraps


embedding_model = None
questions_db = None
answers_db = None
embeddings_db = None
faiss_index_db = None
gemini_model = None
firebase_db = None
firebase_auth_client = None


# --- Flask App Setup ---
flask_app = Flask(__name__)
flask_app.config['SECRET_KEY'] = os.getenv('FLASK_SECRET_KEY', 'your-secret-key-change-this')
CORS(flask_app) 


# --- Firebase Admin (for saving history/feedback) ---
@st.cache_resource
def initialize_firebase():
    """Initialize Firebase Admin and Client"""
    global firebase_db, firebase_auth_client
    
    try:
        # Check if admin already initialized
        firebase_admin.get_app()
    except ValueError:
        # Initialize Admin SDK
        if os.path.exists("firebase_admin_config.json"):
            cred = credentials.Certificate("firebase_admin_config.json")
            firebase_admin.initialize_app(cred)
        else:
            st.error("firebase_admin_config.json not found")
            return None, None
    
    # Get Firestore client
    firebase_db = firestore.client()
    
    # Initialize Web SDK for authentication
    if os.path.exists("firebase_config.json"):
        try:
            with open("firebase_config.json", "r") as f:
                firebase_config = json.load(f)
            
            # Validate required fields
            required_fields = ["apiKey", "authDomain", "projectId", "messagingSenderId", "appId"]
            missing = [field for field in required_fields if not firebase_config.get(field)]
            
            if missing:
                st.error(f"Missing required fields in firebase_config.json: {missing}")
                return firebase_db, None
            
            # Initialize Pyrebase
            pb = pyrebase.initialize_app(firebase_config)
            firebase_auth_client = pb.auth()
            
            st.success(" Firebase initialized successfully!")
            return firebase_db, firebase_auth_client
            
        except json.JSONDecodeError as e:
            st.error(f"Invalid JSON in firebase_config.json: {e}")
            return firebase_db, None
        except Exception as e:
            st.error(f"Firebase client initialization failed: {e}")
            return firebase_db, None
    else:
        st.error("firebase_config.json not found")
        return firebase_db, None

def initialize_firebase_for_api():
    """Initialize Firebase for API use (without Streamlit caching)"""
    global firebase_db, firebase_auth_client
    
    if firebase_db and firebase_auth_client:
        return firebase_db, firebase_auth_client
    
    try:
        # Check if admin already initialized
        firebase_admin.get_app()
    except ValueError:
        # Initialize Admin SDK
        if os.path.exists("firebase_admin_config.json"):
            cred = credentials.Certificate("firebase_admin_config.json")
            firebase_admin.initialize_app(cred)
        else:
            return None, None
    
    # Get Firestore client
    firebase_db = firestore.client()
    
    # Initialize Web SDK for authentication
    if os.path.exists("firebase_config.json"):
        try:
            with open("firebase_config.json", "r") as f:
                firebase_config = json.load(f)
            
            pb = pyrebase.initialize_app(firebase_config)
            firebase_auth_client = pb.auth()
            
            return firebase_db, firebase_auth_client
            
        except Exception as e:
            return firebase_db, None
    else:
        return firebase_db, None

@st.cache_resource
def load_embedding_model():
    """Load the sentence transformer model"""
    global embedding_model
    try:
        embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        return embedding_model
    except Exception as e:
        st.error(f"Error loading embedding model: {e}")
        return None

def load_embedding_model_for_api():
    """Load embedding model for API use"""
    global embedding_model
    if embedding_model:
        return embedding_model
    
    try:
        embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        return embedding_model
    except Exception as e:
        return None

@st.cache_resource
def initialize_gemini():
    """Initialize Gemini AI model"""
    global gemini_model
    load_dotenv()
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    if not GEMINI_API_KEY:
        st.error("Missing GEMINI_API_KEY in environment variables")
        return None
    
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        gemini_model = genai.GenerativeModel("gemini-2.5-flash")
        return gemini_model
    except Exception as e:
        st.error(f"Error initializing Gemini: {e}")
        return None

def initialize_gemini_for_api():
    """Initialize Gemini for API use"""
    global gemini_model
    if gemini_model:
        return gemini_model
    
    load_dotenv()
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    if not GEMINI_API_KEY:
        return None
    
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        gemini_model = genai.GenerativeModel("gemini-2.0-flash-exp")
        return gemini_model
    except Exception as e:
        return None

# --- CONFIG & CONSTANTS ---
EMBEDDINGS_FILE = "embeddings.npy"
INDEX_FILE = "faiss.index"
QUESTIONS_FILE = "questions.pkl"
ANSWERS_FILE = "answers.pkl"
CSV_FILE = "qa_data.csv"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.75

MENSTRUAL_KEYWORDS = [
    "menstruation", "menstrual", "period", "cycle", "PMS", "cramps", "tampon", "pad",
    "menstrual cup", "ovulation", "fertility", "pregnancy", "menopause", "reproductive",
    "uterus", "bleeding", "spotting", "PCOS", "fibroids", "hormones", "endometriosis",
    "women's health", "gynecology", "contraception", "birth control", "pregnancy test",
    "irregular period", "heavy bleeding", "missed period", "late period"
]

def create_sample_data():
    """Create sample Q&A data if CSV doesn't exist"""
    if not os.path.exists(CSV_FILE):
        sample_data = {
            'Question': [
                "What are common symptoms of PMS?",
                "How long does a normal menstrual cycle last?",
                "What causes menstrual cramps?",
                "When should I see a doctor about my period?",
                "What is PCOS?",
                "How can I track my menstrual cycle?",
                "What are the signs of ovulation?",
                "Is it normal to have irregular periods?",
                "What foods help with menstrual cramps?",
                "How much bleeding is normal during periods?"
            ],
            'Answer': [
                "Common PMS symptoms include bloating, breast tenderness, mood swings, irritability, food cravings, fatigue, and headaches. These typically occur 1-2 weeks before your period.",
                "A normal menstrual cycle lasts between 21-35 days, with the average being 28 days. The menstrual flow typically lasts 3-7 days.",
                "Menstrual cramps are caused by uterine contractions triggered by prostaglandins. Higher levels of prostaglandins can cause more severe cramping.",
                "See a doctor if you have severe pain, very heavy bleeding, periods lasting over 7 days, missed periods, or bleeding between periods.",
                "PCOS (Polycystic Ovary Syndrome) is a hormonal disorder affecting women of reproductive age, characterized by irregular periods, excess androgen, and polycystic ovaries.",
                "You can track your cycle using apps, calendars, or journals. Note start dates, flow intensity, symptoms, and cycle length patterns.",
                "Ovulation signs include changes in cervical mucus (clear and stretchy), slight temperature rise, mild pelvic pain, and increased libido.",
                "Irregular periods can be normal, especially during puberty and perimenopause. However, sudden changes should be evaluated by a healthcare provider.",
                "Foods that may help include leafy greens, fish rich in omega-3s, bananas, ginger, chamomile tea, and foods rich in magnesium and calcium.",
                "Normal menstrual flow is typically 30-40ml total over 3-7 days. Changing a pad/tampon every 2-4 hours is generally normal."
            ]
        }
        df = pd.DataFrame(sample_data)
        df.to_csv(CSV_FILE, index=False)


def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = request.headers.get('Authorization')
        
        if not token:
            return jsonify({'message': 'Token is missing!'}), 401
        
        try:
            if token.startswith('Bearer '):
                token = token[7:]
           
            data = jwt.decode(token, flask_app.config['SECRET_KEY'], algorithms=["HS256"])
            g.current_user = data['user_id']
        except:
            return jsonify({'message': 'Token is invalid!'}), 401
        
        return f(*args, **kwargs)
    
    return decorated


def login_ui():
    """Enhanced login UI with better error handling"""
    db, auth_client = initialize_firebase()
    
    if not auth_client:
        st.error("🔧 Authentication service is not available. Please check Firebase configuration.")
        st.info("""
        **Setup Instructions:**
        1. Create `firebase_admin_config.json` with your service account key
        2. Create `firebase_config.json` with your web app configuration
        3. Ensure Authentication is enabled in Firebase Console
        """)
        return False
        
    st.subheader(" Login / Sign Up")
    
    tab1, tab2 = st.tabs(["Login", "Sign Up"])
    
    with tab1:
        st.markdown("### Login to your account")
        email = st.text_input("Email", key="login_email", placeholder="Enter your email")
        password = st.text_input("Password", type="password", key="login_password", placeholder="Enter your password")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button(" Login", use_container_width=True):
                if not email or not password:
                    st.warning(" Please enter both email and password")
                    return False
                    
                with st.spinner("Signing in..."):
                    try:
                        user = auth_client.sign_in_with_email_and_password(email, password)
                        st.session_state["user"] = user
                        st.session_state["user_email"] = email
                        st.success(f" Welcome back, {email}!")
                        time.sleep(1)
                        st.rerun()
                    except Exception as e:
                        error_msg = str(e).lower()
                        if "invalid_password" in error_msg or "wrong-password" in error_msg:
                            st.error("Incorrect password. Please try again.")
                        elif "user_not_found" in error_msg or "email_not_found" in error_msg:
                            st.error("No account found with this email. Please sign up first.")
                        elif "too_many_requests" in error_msg:
                            st.error("Too many failed attempts. Please try again later.")
                        elif "user-disabled" in error_msg:
                            st.error("This account has been disabled.")
                        else:
                            st.error(f"Login failed: {error_msg}")
        
        with col2:
            if st.button("Reset Password", use_container_width=True):
                if not email:
                    st.warning(" Please enter your email first")
                else:
                    try:
                        auth_client.send_password_reset_email(email)
                        st.success(f" Password reset email sent to {email}")
                    except Exception as e:
                        st.error(f"Error sending reset email: {e}")
    
    with tab2:
        st.markdown("### Create new account")
        new_email = st.text_input("Email", key="signup_email", placeholder="Enter your email")
        new_password = st.text_input("Password", type="password", key="signup_password", placeholder="Choose a strong password (6+ chars)")
        confirm_password = st.text_input("Confirm Password", type="password", key="confirm_password", placeholder="Confirm your password")
        
        if st.button("📝 Create Account", use_container_width=True):
            if not new_email or not new_password or not confirm_password:
                st.warning("⚠️ Please fill in all fields")
            elif new_password != confirm_password:
                st.error("Passwords don't match!")
            elif len(new_password) < 6:
                st.error("Password must be at least 6 characters long")
            else:
                with st.spinner("Creating account..."):
                    try:
                        auth_client.create_user_with_email_and_password(new_email, new_password)
                        st.success(" Account created successfully! Please login with your new credentials.")
                    except Exception as e:
                        error_msg = str(e).lower()
                        if "email_exists" in error_msg or "email-already-in-use" in error_msg:
                            st.error("An account with this email already exists. Please login instead.")
                        elif "weak_password" in error_msg or "weak-password" in error_msg:
                            st.error("Password is too weak. Please use a stronger password.")
                        elif "invalid_email" in error_msg or "invalid-email" in error_msg:
                            st.error("Please enter a valid email address.")
                        else:
                            st.error(f"Account creation failed: {error_msg}")
    
    return False

def load_chat_history(user_id, db):
    """Load chat history with error handling"""
    try:
        chats = db.collection("chat_history").document(user_id).collection("sessions").order_by("timestamp").limit(50).stream()
        history = []
        for c in chats:
            data = c.to_dict()
            history.append({
                "q": data.get("question", ""),
                "a": data.get("answer", ""),
                "timestamp": data.get("timestamp"),
                "source": data.get("source", "")
            })
        return history
    except Exception as e:
        st.error(f"Error loading chat history: {e}")
        return []

def save_chat_to_firebase(user_id, question, answer, source, disclaimer, db):
    """Save chat with better error handling"""
    try:
        doc_ref = db.collection("chat_history").document(user_id).collection("sessions").document()
        doc_ref.set({
            "question": question,
            "answer": answer,
            "source": source,
            "disclaimer": disclaimer,
            "timestamp": firestore.SERVER_TIMESTAMP
        })
    except Exception as e:
        st.error(f"Error saving chat: {e}")

def save_feedback_to_firebase(user_id, question, feedback_type, message, db):
    """Save feedback with error handling"""
    try:
        doc_ref = db.collection("feedback").document(user_id).collection("entries").document()
        doc_ref.set({
            "question": question,
            "feedback": feedback_type,
            "message": message,
            "timestamp": firestore.SERVER_TIMESTAMP
        })
    except Exception as e:
        st.error(f"Error saving feedback: {e}")

def has_menstrual_keyword_fuzzy(question, threshold=75):
    """Check for menstrual health keywords with fuzzy matching"""
    q_lower = question.lower()
    return any(fuzz.partial_ratio(kw, q_lower) >= threshold for kw in MENSTRUAL_KEYWORDS)

def in_scope_with_context(current_question, history_questions, gemini_model, N=5):
    """Enhanced scope checking with better context awareness"""
    # 1. Direct keyword matching
    if has_menstrual_keyword_fuzzy(current_question):
        return True
    
    # 2. Check for follow-up patterns
    followup_patterns = [
        "what about", "tell me more", "what should i do", "how do i", "what if",
        "is it normal", "should i", "can i", "what are the", "how long",
        "when should", "is there", "what causes", "why does", "how can"
    ]
    
    is_followup = any(pattern in current_question.lower() for pattern in followup_patterns)
    context_has_scope = any(has_menstrual_keyword_fuzzy(q) for q in history_questions[-N:])
    
    if is_followup and context_has_scope and len(current_question.split()) < 15:
        return True
    
    # 3. LLM-based scope checking
    if gemini_model:
        try:
            prompt = f"""
            Determine if this question is about menstruation, women's reproductive health, or related topics.
            
            Question: "{current_question}"
            
            Examples of IN-SCOPE questions:
            - "What helps with period pain?"
            - "Is spotting between periods normal?"
            - "How do birth control pills affect periods?"
            - "What are signs of PCOS?"
            
            Examples of OUT-OF-SCOPE questions:
            - "What's the weather like?"
            - "How do I cook pasta?"
            - "What's the capital of France?"
            - "How to fix my car?"
            
            Answer with only: IN-SCOPE or OUT-OF-SCOPE
            """
            
            response = gemini_model.generate_content(prompt)
            result = response.text.strip().upper()
            return "IN-SCOPE" in result
        except Exception as e:
            # Fallback to keyword matching if LLM fails
            return has_menstrual_keyword_fuzzy(current_question, threshold=60)
    
    return False

def hash_file(filepath):
    """Generate hash for file change detection"""
    try:
        with open(filepath, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except FileNotFoundError:
        return None

def save_pickle(obj, path):
    """Save object to pickle file"""
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def load_pickle(path):
    """Load object from pickle file"""
    with open(path, "rb") as f:
        return pickle.load(f)

def prepare_embeddings_and_index():
    """Prepare embeddings and FAISS index with caching"""
    global questions_db, answers_db, embeddings_db, faiss_index_db
    
    create_sample_data()
    
    csv_hash = hash_file(CSV_FILE)
    hash_file_path = "csv.hash"
    prev_hash = None
    
    if os.path.exists(hash_file_path):
        with open(hash_file_path, "r") as f:
            prev_hash = f.read().strip()
    
    # Check if we can use cached embeddings
    files_exist = all(os.path.exists(f) for f in [EMBEDDINGS_FILE, INDEX_FILE, QUESTIONS_FILE, ANSWERS_FILE])
    
    if prev_hash == csv_hash and files_exist and questions_db is not None:
        return questions_db, answers_db, embeddings_db, faiss_index_db
    
    if prev_hash == csv_hash and files_exist:
        # Load cached data
        embeddings_db = np.load(EMBEDDINGS_FILE)
        faiss_index_db = faiss.read_index(INDEX_FILE)
        questions_db = load_pickle(QUESTIONS_FILE)
        answers_db = load_pickle(ANSWERS_FILE)
    else:
        # Generate new embeddings
        df = pd.read_csv(CSV_FILE)
        questions_db = df['Question'].astype(str).tolist()
        answers_db = df['Answer'].astype(str).tolist()
        
        model = load_embedding_model_for_api() or load_embedding_model()
        if not model:
            return None, None, None, None
        
        embeddings_db = model.encode(questions_db, show_progress_bar=False, convert_to_numpy=True)
        
        # Create FAISS index
        dimension = embeddings_db.shape[1]
        faiss_index_db = faiss.IndexFlatL2(dimension)
        faiss_index_db.add(embeddings_db)
        
        # Save everything
        np.save(EMBEDDINGS_FILE, embeddings_db)
        faiss.write_index(faiss_index_db, INDEX_FILE)
        save_pickle(questions_db, QUESTIONS_FILE)
        save_pickle(answers_db, ANSWERS_FILE)
        
        with open(hash_file_path, "w") as f:
            f.write(csv_hash)
    
    return questions_db, answers_db, embeddings_db, faiss_index_db

def get_top_answers(user_question, model, embeddings, faiss_index, questions, answers, k=3):
    """Get top k answers from CSV database"""
    user_embedding = model.encode([user_question], convert_to_numpy=True)
    D, I = faiss_index.search(user_embedding, k=k)
    
    matched_answers = []
    for distance, idx in zip(D[0], I[0]):
        similarity_score = 1 - distance / 2
        if similarity_score >= SIMILARITY_THRESHOLD:
            matched_answers.append({
                'question': questions[idx],
                'answer': answers[idx],
                'score': similarity_score,
                'idx': idx
            })
    
    return matched_answers

def assess_answer_completeness(user_question, matched_answers, gemini_model):
    """Assess if CSV answers are complete enough for the user's question"""
    if not matched_answers or not gemini_model:
        return False
    
    # Get the best matching answer
    best_match = matched_answers[0]
    
    try:
        prompt = f"""
        User asked: "{user_question}"
        
        Database answer available: "{best_match['answer']}"
        
        Question: Does this database answer COMPLETELY address the user's question without needing additional information?
        
        Consider it COMPLETE only if:
        - It directly answers what the user asked
        - It provides sufficient detail for their specific question
        - No important information is missing
        - The user wouldn't need follow-up clarification
        
        Answer with only: COMPLETE or PARTIAL
        """
        
        response = gemini_model.generate_content(prompt)
        result = response.text.strip().upper()
        return "COMPLETE" in result
    except Exception as e:
        return False

def generate_comprehensive_answer(user_question, matched_answers, context_history, gemini_model):
    """Generate answer using 3-way system: CSV, CSV+AI, or AI only"""
    if not gemini_model:
        return "AI service unavailable", "Error", ""
    
    # Prepare context
    context_strs = []
    for turn in context_history[-5:]:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        marker = "**User:**" if role == "user" else "**Assistant:**"
        context_strs.append(f"{marker} {content}")
    context_block = "\n".join(context_strs)
    
    if matched_answers:
        # Check if CSV answer is complete
        is_complete = assess_answer_completeness(user_question, matched_answers, gemini_model)
        
        if is_complete and matched_answers[0]['score'] >= 0.85:  # High similarity + complete
            # Path 1: CSV ONLY - return database answer directly
            best_answer = matched_answers[0]['answer']
            source = "CSV"
            disclaimer = "This information is from our verified medical database. Consult healthcare providers for personalized advice."
            return best_answer, source, disclaimer
        else:
            # Path 2: CSV+AI - enhance partial answers
            db_info = "\n".join([
                f"Database Q: {match['question']}\nDatabase A: {match['answer']}"
                for match in matched_answers[:2]
            ])
            
            prompt = f"""
            Context from recent conversation:
            {context_block}
            
            User's current question: {user_question}
            
            Relevant information from medical database:
            {db_info}
            
            Instructions:
            1. Use the database information as your foundation
            2. Add important additional information to make the answer complete
            3. Address any aspects of the question not fully covered by the database
            4. Keep the response clear, supportive, and medically accurate
            5. Mention consulting healthcare providers when appropriate
            
            Provide a complete, enhanced answer:
            """
            
            source = "CSV+AI"
            disclaimer = "This combines verified database information with AI enhancement. Consult healthcare providers for personalized advice."
    else:
        # Path 3: AI ONLY - no relevant database matches
        prompt = f"""
        Context from recent conversation:
        {context_block}
        
        User's question: {user_question}
        
        Please provide a helpful, accurate answer about menstrual health and women's reproductive health.
        Be supportive, medically accurate, and mention consulting healthcare providers when appropriate.
        
        Answer:
        """
        
        source = "AI"
        disclaimer = "This is AI-generated health information. Please consult healthcare providers for personalized medical advice."
    
    try:
        response = gemini_model.generate_content(prompt)
        answer = response.text.strip()
        return answer, source, disclaimer
    except Exception as e:
        return "I apologize, but I'm having trouble generating a response right now. Please try rephrasing your question.", "Error", ""

def generate_followups(user_question, model, faiss_index, questions, gemini_model, top_k=10):
    """Generate intelligent follow-up questions that users would naturally ask"""
    try:
        query_emb = model.encode([user_question]).astype("float32")
        D, I = faiss_index.search(query_emb, top_k)
        
        top_questions = [questions[i] for i in I[0] if i < len(questions)]
        
        if not top_questions or not gemini_model:
            return []
        
        prompt = f"""
        A user just asked about women's health: "{user_question}"
        
        Based on this question and related topics: {top_questions[:5]}
        
        Generate exactly 3 follow-up questions that this user would naturally want to ask next to learn more about their concern.
        
        Think like the user - what would THEY want to know next? Examples:
        - If they asked about symptoms, they might want to know about causes or treatments
        - If they asked about a condition, they might want to know about prevention or management
        - If they asked about general info, they might want to know about specific scenarios
        
        Make the questions:
        - From the user's perspective (what THEY would ask)
        - Naturally flowing from their original question
        - Practical and specific to women's health
        - Complete questions ending with ?
        
        Respond with ONLY the 3 questions the user would ask, one per line:
        """
        
        response = gemini_model.generate_content(prompt)
        text = response.text.strip()
        
        # Clean parsing - split by lines and clean each one
        followups = []
        lines = text.split('\n')
        
        for line in lines:
            # Remove any numbering, bullets, or extra whitespace
            clean_line = re.sub(r'^\d+\.?\s*', '', line.strip())
            clean_line = re.sub(r'^[-*•]\s*', '', clean_line)
            clean_line = clean_line.strip()
            
            # Only add if it's a substantial question
            if clean_line and len(clean_line) > 15 and '?' in clean_line:
                followups.append(clean_line)
        
        return followups[:3] if len(followups) >= 3 else followups
        
    except Exception as e:
        print(f"Error generating follow-ups: {e}")
        return []

# --- FLASK API ENDPOINTS ---

@flask_app.route('/api/auth/login', methods=['POST'])
def api_login():
    """API login endpoint"""
    try:
        data = request.json
        email = data.get('email')
        password = data.get('password')
        
        if not email or not password:
            return jsonify({'error': 'Email and password required'}), 400
        
        db, auth_client = initialize_firebase_for_api()
        if not auth_client:
            return jsonify({'error': 'Authentication service unavailable'}), 500
        
        try:
            user = auth_client.sign_in_with_email_and_password(email, password)
            
            # Generate JWT token for API usage
            token = jwt.encode({
                'user_id': user['localId'],
                'email': email,
                'exp': datetime.utcnow() + timedelta(days=30)
            }, flask_app.config['SECRET_KEY'])
            
            return jsonify({
                'message': 'Login successful',
                'token': token,
                'user_id': user['localId'],
                'email': email
            })
            
        except Exception as e:
            error_msg = str(e).lower()
            if "invalid_password" in error_msg:
                return jsonify({'error': 'Invalid password'}), 401
            elif "user_not_found" in error_msg:
                return jsonify({'error': 'User not found'}), 404
            else:
                return jsonify({'error': 'Login failed'}), 401
                
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@flask_app.route('/api/auth/register', methods=['POST'])
def api_register():
    """API registration endpoint"""
    try:
        data = request.json
        email = data.get('email')
        password = data.get('password')
        
        if not email or not password:
            return jsonify({'error': 'Email and password required'}), 400
            
        if len(password) < 6:
            return jsonify({'error': 'Password must be at least 6 characters'}), 400
        
        db, auth_client = initialize_firebase_for_api()
        if not auth_client:
            return jsonify({'error': 'Authentication service unavailable'}), 500
        
        try:
            auth_client.create_user_with_email_and_password(email, password)
            return jsonify({'message': 'Account created successfully'})
            
        except Exception as e:
            error_msg = str(e).lower()
            if "email_exists" in error_msg:
                return jsonify({'error': 'Email already exists'}), 409
            else:
                return jsonify({'error': 'Registration failed'}), 400
                
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@flask_app.route('/api/ask', methods=['POST'])
@token_required
def api_ask_question():
    """API endpoint to ask a health question"""
    try:
        data = request.json
        question = data.get('question', '').strip()
        conversation_history = data.get('conversation_history', [])
        
        if not question:
            return jsonify({'error': 'Question is required'}), 400
        
        # Initialize services
        gemini_model = initialize_gemini_for_api()
        if not gemini_model:
            return jsonify({'error': 'AI service unavailable'}), 500
            
        # Get recent user questions for context checking
        recent_questions = [
            turn["content"] for turn in conversation_history 
            if turn.get("role") == "user"
        ][-5:]
        
        # Check if question is in scope
        in_scope = in_scope_with_context(question, recent_questions, gemini_model)
        
        if not in_scope:
            return jsonify({
                'error': 'Out of scope',
                'message': 'I specialize in women\'s health and menstrual wellness. Please ask questions related to periods, reproductive health, or women\'s wellness concerns.'
            }), 400
        
        # Prepare data
        data_ready = prepare_embeddings_and_index()
        if data_ready[0] is None:
            return jsonify({'error': 'Database service unavailable'}), 500
            
        questions_db, answers_db, embeddings_db, faiss_index_db = data_ready
        model = load_embedding_model_for_api()
        
        if not model:
            return jsonify({'error': 'Embedding service unavailable'}), 500
        
        # Get relevant answers from database
        matched_answers = get_top_answers(question, model, embeddings_db, faiss_index_db, questions_db, answers_db, k=3)
        
        # Generate comprehensive answer
        answer, source, disclaimer = generate_comprehensive_answer(
            question, matched_answers, conversation_history[-10:], gemini_model
        )
        
        # Generate follow-up questions
        followups = generate_followups(question, model, faiss_index_db, questions_db, gemini_model)
        
        # Save to Firebase if available
        db, _ = initialize_firebase_for_api()
        if db and hasattr(g, 'current_user'):
            try:
                save_chat_to_firebase(g.current_user, question, answer, source, disclaimer, db)
            except Exception as e:
                # Don't fail the request if saving fails
                pass
        
        return jsonify({
            'question': question,
            'answer': answer,
            'source': source,
            'disclaimer': disclaimer,
            'followup_questions': followups,
            'matched_answers_count': len(matched_answers)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@flask_app.route('/api/history', methods=['GET'])
@token_required
def api_get_history():
    """API endpoint to get chat history"""
    try:
        limit = request.args.get('limit', 50, type=int)
        
        db, _ = initialize_firebase_for_api()
        if not db:
            return jsonify({'error': 'Database service unavailable'}), 500
        
        user_id = g.current_user
        
        try:
            chats = db.collection("chat_history").document(user_id).collection("sessions").order_by("timestamp", direction=firestore.Query.DESCENDING).limit(limit).stream()
            history = []
            for c in chats:
                data = c.to_dict()
                history.append({
                    "id": c.id,
                    "question": data.get("question", ""),
                    "answer": data.get("answer", ""),
                    "timestamp": data.get("timestamp"),
                    "source": data.get("source", "")
                })
            
            return jsonify({
                'history': history,
                'count': len(history)
            })
            
        except Exception as e:
            return jsonify({'error': f'Failed to load history: {str(e)}'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@flask_app.route('/api/feedback', methods=['POST'])
@token_required
def api_submit_feedback():
    """API endpoint to submit feedback"""
    try:
        data = request.json
        question = data.get('question', '')
        feedback_type = data.get('feedback_type', '')  # 'positive', 'negative', 'text'
        message = data.get('message', '')
        
        if not feedback_type:
            return jsonify({'error': 'Feedback type is required'}), 400
        
        db, _ = initialize_firebase_for_api()
        if not db:
            return jsonify({'error': 'Database service unavailable'}), 500
        
        user_id = g.current_user
        
        try:
            save_feedback_to_firebase(user_id, question, feedback_type, message, db)
            return jsonify({'message': 'Feedback saved successfully'})
        except Exception as e:
            return jsonify({'error': f'Failed to save feedback: {str(e)}'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@flask_app.route('/api/followup', methods=['POST'])
@token_required
def api_get_followups():
    """API endpoint to get follow-up questions"""
    try:
        data = request.json
        question = data.get('question', '').strip()
        
        if not question:
            return jsonify({'error': 'Question is required'}), 400
        
        # Initialize services
        gemini_model = initialize_gemini_for_api()
        model = load_embedding_model_for_api()
        
        if not gemini_model or not model:
            return jsonify({'error': 'AI services unavailable'}), 500
            
        # Prepare data
        data_ready = prepare_embeddings_and_index()
        if data_ready[0] is None:
            return jsonify({'error': 'Database service unavailable'}), 500
            
        questions_db, answers_db, embeddings_db, faiss_index_db = data_ready
        
        # Generate follow-up questions
        followups = generate_followups(question, model, faiss_index_db, questions_db, gemini_model)
        
        return jsonify({
            'question': question,
            'followup_questions': followups
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@flask_app.route('/api/scope-check', methods=['POST'])
def api_scope_check():
    """API endpoint to check if a question is in scope"""
    try:
        data = request.json
        question = data.get('question', '').strip()
        conversation_history = data.get('conversation_history', [])
        
        if not question:
            return jsonify({'error': 'Question is required'}), 400
        
        gemini_model = initialize_gemini_for_api()
        
        # Get recent user questions for context
        recent_questions = [
            turn["content"] for turn in conversation_history 
            if turn.get("role") == "user"
        ][-5:]
        
        in_scope = in_scope_with_context(question, recent_questions, gemini_model)
        
        return jsonify({
            'question': question,
            'in_scope': in_scope,
            'scope_message': 'Question is about women\'s health' if in_scope else 'Question is outside women\'s health scope'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def clear_input_state():
    """Helper function to clear input-related session state"""
    keys_to_clear = [
        "user_input", 
        "process_followup", 
        "followup_question", 
        "last_processed_question"
    ]
    for key in keys_to_clear:
        if key in st.session_state:
            st.session_state[key] = ""

def main():
    # Page configuration
    st.set_page_config(
        page_title="Women's Health Assistant",
        page_icon="",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.markdown("""
    <style>
    .main-header {
        text-align: center;
        color: #FF69B4;
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .user-message {
        color:white;
        border-left: 4px solid #2196F3;
    }
    .assistant-message {
        color:white;
        border-left: 4px solid #9C27B0;
    }
    .followup-button {
        margin: 0.2rem;
        padding: 0.5rem 1rem;
        border-radius: 20px;
        border: 1px solid #FF69B4;
        background-color: white;
        color: #FF69B4;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if "user_input" not in st.session_state:
        st.session_state["user_input"] = ""
    if "pending_input" not in st.session_state:
        st.session_state["pending_input"] = None
    if "conv_history" not in st.session_state:
        st.session_state["conv_history"] = []
    if "feedback_store" not in st.session_state:
        st.session_state["feedback_store"] = []
    if "feedback_given" not in st.session_state:
        st.session_state["feedback_given"] = False
    if "last_asked" not in st.session_state:
        st.session_state["last_asked"] = None
    if "show_history" not in st.session_state:
        st.session_state["show_history"] = False
    if "process_followup" not in st.session_state:
        st.session_state["process_followup"] = False
    if "followup_question" not in st.session_state:
        st.session_state["followup_question"] = ""
    if "pending_followup" not in st.session_state:
        st.session_state["pending_followup"] = None
    if "last_processed_question" not in st.session_state:
        st.session_state["last_processed_question"] = ""

    # Header
    st.markdown('<h1 class="main-header">Women\'s Health Assistant</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #666;">Your trusted companion for menstrual health and reproductive wellness questions</p>', unsafe_allow_html=True)
    
    # Sidebar for user authentication and settings
    with st.sidebar:
        st.markdown("### User Account")
        
        if "user" not in st.session_state:
            login_ui()
        else:
            user_email = st.session_state.get("user_email", "User")
            st.success(f"Welcome, {user_email}!")
            
            if st.button("Logout", use_container_width=True):
                for key in ["user", "user_email", "conv_history", "feedback_store"]:
                    if key in st.session_state:
                        del st.session_state[key]
                st.rerun()
            
            st.markdown("---")
            st.markdown("### Chat Options")
            
            if st.button("New Conversation", use_container_width=True):
                st.session_state["conv_history"] = []
                st.session_state["feedback_store"] = []
                st.session_state["feedback_given"] = False
                clear_input_state()
                st.rerun()
            
            st.session_state["show_history"] = st.checkbox("Show Chat History", value=st.session_state["show_history"])
            
            if st.session_state["conv_history"]:
                user_questions = len([turn for turn in st.session_state["conv_history"] if turn["role"] == "user"])
                st.metric("Questions Asked", user_questions)
    
    # Main chat interface
    if "user" not in st.session_state:
        st.info("Please login or create an account in the sidebar to start chatting!")
        return
    
    # Initialize services
    db, auth_client = initialize_firebase()
    gemini_model = initialize_gemini()
    
    # Process any pending follow-up question first
    def process_question(question_text):
        """Helper function to process any question (regular or follow-up)"""
        recent_questions = [
            turn["content"] for turn in st.session_state['conv_history'] 
            if turn["role"] == "user"
        ][-5:]
        
        in_scope = in_scope_with_context(question_text, recent_questions, gemini_model)
        
        if in_scope:
            data_ready = prepare_embeddings_and_index()
            if data_ready[0] is None:
                st.error("Failed to prepare Q&A database")
                return False
            
            questions, answers, embeddings, faiss_index = data_ready
            model = load_embedding_model()
            
            if model:
                with st.spinner("Processing your question..."):
                    # Add user question to conversation
                    st.session_state['conv_history'].append({"role": "user", "content": question_text})
                    
                    # Get matched answers
                    matched_answers = get_top_answers(question_text, model, embeddings, faiss_index, questions, answers, k=3)
                    
                    # Generate comprehensive answer
                    answer, source, disclaimer = generate_comprehensive_answer(
                        question_text, matched_answers, st.session_state['conv_history'][-10:], gemini_model
                    )
                    
                    # Add assistant response to conversation
                    st.session_state['conv_history'].append({
                        "role": "assistant", 
                        "content": answer,
                        "source": source,
                        "disclaimer": disclaimer
                    })
                    
                    # Reset feedback state for new question
                    st.session_state["feedback_given"] = False
                    
                    # Save to Firebase if available
                    if db and "user" in st.session_state:
                        user_id = st.session_state["user"]["localId"]
                        save_chat_to_firebase(user_id, question_text, answer, source, disclaimer, db)
                    
                    return True
        else:
            st.warning("I specialize in women's health and menstrual wellness. Please ask questions related to periods, reproductive health, or women's wellness concerns.")
            return False
    
    # Check for pending follow-up question
    if st.session_state.get("pending_followup"):
        followup_question = st.session_state["pending_followup"]
        st.session_state["pending_followup"] = None  # Clear it immediately
        
        # Process the follow-up question
        if process_question(followup_question):
            st.rerun()
    
    # Regular input handling
    col1, col2 = st.columns([4, 1])
    
    with col1:
        user_input = st.text_input(
            "Ask your question about women's health:",
            value="",
            key="main_input",
            placeholder="e.g., What helps with period cramps? Is spotting normal?",
        )
        
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        ask_button = st.button("Ask", use_container_width=True, type="primary")

    # Process regular input
    if user_input.strip() and ask_button:
        user_question = user_input.strip()
        # Process the regular question
        if process_question(user_question):
            st.rerun()
    
    # Display conversation
    if st.session_state['conv_history']:
        st.markdown("### Conversation")
        
        recent_history = st.session_state['conv_history'][-20:]
        
        for i, turn in enumerate(recent_history):
            if turn['role'] == "user":
                with st.container():
                    st.markdown(f"""
                    <div class="chat-message user-message">
                        <strong>You:</strong> {turn['content']}
                    </div>
                    """, unsafe_allow_html=True)
            else:
                with st.container():
                    st.markdown(f"""
                    <div class="chat-message assistant-message">
                        <strong>Assistant:</strong> {turn['content']}
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Display source and disclaimer
                    source = turn.get('source', 'Unknown')
                    disclaimer = turn.get('disclaimer', '')
                    
                    if source == "CSV":
                        source_color = "#4CAF50"
                        source_icon = ""
                    elif source == "CSV+AI":
                        source_color = "#FF9800"
                        source_icon = ""
                    elif source == "AI":
                        source_color = "#2196F3"
                        source_icon = ""
                    else:
                        source_color = "#666"
                        source_icon = ""
                    
                    st.markdown(f"""
                    <div style="margin-top: 0.5rem; margin-bottom: 1rem;">
                        <small style="color: {source_color}; font-weight: bold;">
                            {source_icon} Source: {source}
                        </small>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if disclaimer:
                        st.markdown(f"""
                        <div style="margin-bottom: 1rem;">
                            <small style="color: #666; font-style: italic;">
                                {disclaimer}
                            </small>
                        </div>
                        """, unsafe_allow_html=True)
        
        # Show feedback buttons for the last assistant response
        if recent_history and recent_history[-1]['role'] == "assistant":
            st.markdown("---")
            col1, col2, col3, col4, col5 = st.columns([1, 1, 2, 2, 2])
            
            with col1:
                if st.button("👍", help="This was helpful") and not st.session_state["feedback_given"]:
                    st.session_state["feedback_store"].append(("helpful", "thumbs_up"))
                    st.session_state["feedback_given"] = True
                    if db and "user" in st.session_state:
                        user_id = st.session_state["user"]["localId"]
                        save_feedback_to_firebase(user_id, user_question, "positive", "", db)
                    st.success("Thanks!")
            
            with col2:
                if st.button("👎", help="This could be better") and not st.session_state["feedback_given"]:
                    st.session_state["feedback_store"].append(("needs_improvement", "thumbs_down"))
                    st.session_state["feedback_given"] = True
                    if db and "user" in st.session_state:
                        user_id = st.session_state["user"]["localId"]
                        save_feedback_to_firebase(user_id, user_question, "negative", "", db)
                    st.info("Thanks for the feedback! We'll improve.")
            
            with col3:
                feedback_text = st.text_input("Additional feedback:", placeholder="How can we improve?", key="feedback_input")
                if feedback_text and not st.session_state["feedback_given"]:
                    st.session_state["feedback_store"].append(("text_feedback", feedback_text))
                    st.session_state["feedback_given"] = True
                    if db and "user" in st.session_state:
                        user_id = st.session_state["user"]["localId"]
                        save_feedback_to_firebase(user_id, user_question, "text", feedback_text, db)
                    st.success("Feedback saved!")
            
            with col4:
                if st.button("Ask Another Question", use_container_width=True):
                    clear_input_state()
                    st.rerun()
            
            with col5:
                if st.button("Copy Last Response", use_container_width=True):
                    if recent_history:
                        last_response = recent_history[-1]['content']
                        st.code(last_response, language=None)
                        st.success("Response displayed above for copying!")
        
        # Generate and display follow-up suggestions
        if st.session_state['conv_history'] and gemini_model:
            last_user_question = None
            for turn in reversed(st.session_state['conv_history']):
                if turn['role'] == "user":
                    last_user_question = turn['content']
                    break
            
            if last_user_question:
                data_ready = prepare_embeddings_and_index()
                if data_ready[0] is not None:
                    questions, answers, embeddings, faiss_index = data_ready
                    model = load_embedding_model()
                    
                    if model:
                        followups = generate_followups(last_user_question, model, faiss_index, questions, gemini_model)
                        
                        if followups:
                            st.markdown("---")
                            st.markdown("### You might also want to know:")
                            
                            # Display follow-up buttons in columns for better layout
                            for i, followup_question in enumerate(followups):
                                # Create a unique key for each button based on conversation length
                                button_key = f"followup_{i}_{hash(last_user_question)}_{len(st.session_state['conv_history'])}"
                                
                                # Display the button
                                if st.button(
                                    f" {followup_question}",
                                    key=button_key,
                                    help="Click to ask this follow-up question",
                                    use_container_width=True
                                ):
                                    # Set the pending followup question
                                    st.session_state["pending_followup"] = followup_question
                                    # Force immediate rerun to process the question
                                    st.rerun()
    
    # Chat History Section (if enabled)
    if st.session_state["show_history"] and db and "user" in st.session_state:
        st.markdown("---")
        st.markdown("### Previous Conversations")
        
        user_id = st.session_state["user"]["localId"]
        history = load_chat_history(user_id, db)
        
        if history:
            with st.expander(f"View {len(history)} previous conversations"):
                for i, chat in enumerate(reversed(history[-20:]), 1):
                    timestamp = "Recently" if not chat.get("timestamp") else chat["timestamp"]
                    st.markdown(f"**Q{i}:** {chat['q']}")
                    st.markdown(f"**A{i}:** {chat['a'][:200]}{'...' if len(chat['a']) > 200 else ''}")
                    st.markdown(f"*Source: {chat.get('source', 'Unknown')} - {timestamp}*")
                    st.markdown("---")
        else:
            st.info("No previous conversations found.")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; font-size: 0.8rem;'>
        Made with care for women's health and wellness<br>
        Remember: This assistant provides information, not medical diagnosis.<br>
        Always consult healthcare professionals for personalized medical advice.
    </div>
    """, unsafe_allow_html=True)

# --- RUN FUNCTIONS ---
def run_flask_app():
    """Run Flask API in a separate thread"""
    flask_app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)

def run_streamlit_and_flask():
    """Run both Streamlit and Flask"""
    # Start Flask in a background thread
    flask_thread = threading.Thread(target=run_flask_app, daemon=True)
    flask_thread.start()
    
    # Run Streamlit main function
    main()

if __name__ == "__main__":
    import sys
    from datetime import timedelta
    
    # Check if running with streamlit
    if 'streamlit' in sys.modules:
        # Initialize shared resources when running with Streamlit
        prepare_embeddings_and_index()
        initialize_firebase_for_api() 
        initialize_gemini_for_api()
        
        # Start Flask in background and run Streamlit
        flask_thread = threading.Thread(target=run_flask_app, daemon=True)
        flask_thread.start()
        main()
    else:
        # Running Flask only
        flask_app.run(host='0.0.0.0', port=5000, debug=True)