

# =========================
# Imports
# =========================
import os
import re
import json
import time
import pickle
import hashlib
import threading
from functools import wraps
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import faiss

import streamlit as st
from dotenv import load_dotenv
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer

import google.generativeai as genai

import firebase_admin
from firebase_admin import credentials, firestore
import pyrebase

from flask import Flask, request, jsonify, g
from flask_cors import CORS
import jwt

import plotly.graph_objects as go

# =========================
# Globals / Singletons
# =========================
embedding_model = None
questions_db = None
answers_db = None
embeddings_db = None
faiss_index_db = None
gemini_model = None
firebase_db = None
firebase_auth_client = None

# App constants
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

# =========================
# Flask app (API)
# =========================
flask_app = Flask(__name__)
flask_app.config['SECRET_KEY'] = os.getenv('FLASK_SECRET_KEY', 'change-this-secret-key')
CORS(flask_app)

# =========================
# Utilities
# =========================
def hash_file(filepath: str):
    try:
        with open(filepath, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except FileNotFoundError:
        return None

def save_pickle(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def create_sample_data():
    """Create a tiny fallback dataset if CSV_FILE not found."""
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
                "Common PMS symptoms include bloating, breast tenderness, mood swings, irritability, food cravings, fatigue, and headaches. These typically occur 1–2 weeks before your period.",
                "A normal menstrual cycle lasts between 21–35 days, average 28. Flow typically lasts 3–7 days.",
                "Cramps are caused by uterine contractions triggered by prostaglandins. Higher levels → more severe cramping.",
                "See a doctor if severe pain, very heavy bleeding, periods >7 days, missed periods, or bleeding between periods.",
                "PCOS is a hormonal condition with irregular periods, excess androgens, and polycystic ovaries.",
                "Track with apps/calendars; note start dates, flow, symptoms, cycle length.",
                "Ovulation signs: stretchy cervical mucus, slight temp rise, mild pelvic pain, increased libido.",
                "Irregular periods can be normal in puberty/perimenopause; sudden changes need evaluation.",
                "Helpful foods: leafy greens, omega-3 fish, bananas, ginger, chamomile tea, magnesium/calcium-rich foods.",
                "Typical total flow 30–40 ml over 3–7 days; changing pad/tampon every 2–4 hours is common."
            ]
        }
        pd.DataFrame(sample_data).to_csv(CSV_FILE, index=False)

# =========================
# Firebase (Streamlit cached)
# =========================
@st.cache_resource
def initialize_firebase():
    """
    Initialize Firebase Admin SDK (Firestore) + Pyrebase auth (Client).
    Requires:
      - firebase_admin_config.json  (service account)
      - firebase_config.json        (web app config)
    """
    global firebase_db, firebase_auth_client
    # Admin
    try:
        firebase_admin.get_app()
    except ValueError:
        if os.path.exists("firebase_admin_config.json"):
            cred = credentials.Certificate("firebase_admin_config.json")
            firebase_admin.initialize_app(cred)
        else:
            st.error("firebase_admin_config.json not found.")
            return None, None
    firebase_db = firestore.client()

    # Client
    if not os.path.exists("firebase_config.json"):
        st.error("firebase_config.json not found.")
        return firebase_db, None
    try:
        with open("firebase_config.json", "r") as f:
            firebase_config = json.load(f)
        required = ["apiKey", "authDomain", "projectId", "messagingSenderId", "appId"]
        missing = [k for k in required if not firebase_config.get(k)]
        if missing:
            st.error(f"Missing fields in firebase_config.json: {missing}")
            return firebase_db, None
        pb = pyrebase.initialize_app(firebase_config)
        firebase_auth_client = pb.auth()
        st.success("Firebase initialized.")
        return firebase_db, firebase_auth_client
    except Exception as e:
        st.error(f"Firebase client init failed: {e}")
        return firebase_db, None

def initialize_firebase_for_api():
    """Non-streamlit version for Flask routes."""
    global firebase_db, firebase_auth_client
    if firebase_db and firebase_auth_client:
        return firebase_db, firebase_auth_client
    try:
        firebase_admin.get_app()
    except ValueError:
        if os.path.exists("firebase_admin_config.json"):
            cred = credentials.Certificate("firebase_admin_config.json")
            firebase_admin.initialize_app(cred)
        else:
            return None, None
    firebase_db = firestore.client()
    if os.path.exists("firebase_config.json"):
        try:
            with open("firebase_config.json", "r") as f:
                firebase_config = json.load(f)
            pb = pyrebase.initialize_app(firebase_config)
            firebase_auth_client = pb.auth()
            return firebase_db, firebase_auth_client
        except Exception:
            return firebase_db, None
    return firebase_db, None

# =========================
# Embeddings / FAISS
# =========================
@st.cache_resource
def load_embedding_model():
    global embedding_model
    try:
        embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return embedding_model
    except Exception as e:
        st.error(f"Embedding model load error: {e}")
        return None

def load_embedding_model_for_api():
    global embedding_model
    if embedding_model:
        return embedding_model
    try:
        embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        return embedding_model
    except Exception:
        return None

def prepare_embeddings_and_index():
    """
    Caches embeddings/index to disk. Rebuilds if CSV changed.
    """
    global questions_db, answers_db, embeddings_db, faiss_index_db
    create_sample_data()

    csv_hash = hash_file(CSV_FILE)
    hash_file_path = "csv.hash"
    prev_hash = None
    if os.path.exists(hash_file_path):
        with open(hash_file_path, "r") as f:
            prev_hash = f.read().strip()

    files_exist = all(os.path.exists(f) for f in [EMBEDDINGS_FILE, INDEX_FILE, QUESTIONS_FILE, ANSWERS_FILE])

    if prev_hash == csv_hash and files_exist and questions_db is not None and faiss_index_db is not None:
        return questions_db, answers_db, embeddings_db, faiss_index_db

    if prev_hash == csv_hash and files_exist:
        embeddings_db = np.load(EMBEDDINGS_FILE)
        faiss_index_db = faiss.read_index(INDEX_FILE)
        questions_db = load_pickle(QUESTIONS_FILE)
        answers_db = load_pickle(ANSWERS_FILE)
        return questions_db, answers_db, embeddings_db, faiss_index_db

    # Build fresh
    df = pd.read_csv(CSV_FILE)
    questions_db = df['Question'].astype(str).tolist()
    answers_db = df['Answer'].astype(str).tolist()

    model = load_embedding_model_for_api() or load_embedding_model()
    if not model:
        return None, None, None, None

    embeddings_db = model.encode(questions_db, show_progress_bar=False, convert_to_numpy=True)
    dim = embeddings_db.shape[1]
    faiss_index_db = faiss.IndexFlatL2(dim)
    faiss_index_db.add(embeddings_db.astype('float32'))

    np.save(EMBEDDINGS_FILE, embeddings_db)
    faiss.write_index(faiss_index_db, INDEX_FILE)
    save_pickle(questions_db, QUESTIONS_FILE)
    save_pickle(answers_db, ANSWERS_FILE)
    with open(hash_file_path, "w") as f:
        f.write(csv_hash)
    return questions_db, answers_db, embeddings_db, faiss_index_db

# =========================
# Gemini
# =========================
@st.cache_resource
def initialize_gemini():
    global gemini_model
    load_dotenv()
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        st.error("Missing GEMINI_API_KEY in environment.")
        return None
    try:
        genai.configure(api_key=key)
        gemini_model = genai.GenerativeModel("gemini-2.5-flash")
        return gemini_model
    except Exception as e:
        st.error(f"Gemini init error: {e}")
        return None

def initialize_gemini_for_api():
    global gemini_model
    if gemini_model:
        return gemini_model
    load_dotenv()
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    try:
        genai.configure(api_key=key)
        gemini_model = genai.GenerativeModel("gemini-2.0-flash-exp")
        return gemini_model
    except Exception:
        return None

# =========================
# Retrieval / Reasoning
# =========================
def has_menstrual_keyword_fuzzy(question: str, threshold=75) -> bool:
    q_lower = question.lower()
    return any(fuzz.partial_ratio(kw, q_lower) >= threshold for kw in MENSTRUAL_KEYWORDS)

def in_scope_with_context(current_question: str, history_questions, gem_model, N=5) -> bool:
    if has_menstrual_keyword_fuzzy(current_question):
        return True

    followup_patterns = [
        "what about", "tell me more", "what should i do", "how do i", "what if",
        "is it normal", "should i", "can i", "what are the", "how long",
        "when should", "is there", "what causes", "why does", "how can"
    ]
    is_followup = any(p in current_question.lower() for p in followup_patterns)
    context_has_scope = any(has_menstrual_keyword_fuzzy(q) for q in history_questions[-N:])
    if is_followup and context_has_scope and len(current_question.split()) < 15:
        return True

    if gem_model:
        try:
            prompt = f"""
Determine if this question is about menstruation, women's reproductive health, or related topics.

Question: "{current_question}"

Answer with only: IN-SCOPE or OUT-OF-SCOPE
"""
            resp = gem_model.generate_content(prompt)
            return "IN-SCOPE" in resp.text.strip().upper()
        except Exception:
            return has_menstrual_keyword_fuzzy(current_question, threshold=60)
    return False

def get_top_answers(user_question, model, embeddings, faiss_index, questions, answers, k=3):
    user_embedding = model.encode([user_question], convert_to_numpy=True)
    D, I = faiss_index.search(user_embedding.astype('float32'), k=k)
    matched = []
    for dist, idx in zip(D[0], I[0]):
        sim = 1 - dist / 2
        if sim >= SIMILARITY_THRESHOLD:
            matched.append({'question': questions[idx], 'answer': answers[idx], 'score': sim, 'idx': idx})
    return matched

def assess_answer_completeness(user_question, matched_answers, gem_model):
    if not matched_answers or not gem_model:
        return False
    best = matched_answers[0]
    try:
        prompt = f"""
User asked: "{user_question}"

Database answer: "{best['answer']}"

Does this COMPLETELY address the user's question?
Answer only: COMPLETE or PARTIAL
"""
        resp = gem_model.generate_content(prompt)
        return "COMPLETE" in resp.text.strip().upper()
    except Exception:
        return False

def generate_comprehensive_answer(user_question, matched_answers, context_history, gem_model):
    if not gem_model:
        return "AI service unavailable", "Error", ""

    ctx = []
    for turn in context_history[-5:]:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        marker = "**User:**" if role == "user" else "**Assistant:**"
        ctx.append(f"{marker} {content}")
    context_block = "\n".join(ctx)

    if matched_answers:
        is_complete = assess_answer_completeness(user_question, matched_answers, gem_model)
        if is_complete and matched_answers[0]['score'] >= 0.85:
            return (
                matched_answers[0]['answer'],
                "CSV",
                "Information from verified database. Consult healthcare providers for personalized advice."
            )
        db_info = "\n".join([f"Database Q: {m['question']}\nDatabase A: {m['answer']}" for m in matched_answers[:2]])
        prompt = f"""
Context:
{context_block}

User: {user_question}

Relevant database info:
{db_info}

Instructions:
- Use database info as foundation
- Fill gaps concisely and accurately
- Be supportive and note medical consultation when relevant
Provide the final enhanced answer:
"""
        source = "CSV+AI"
        disclaimer = "Verified database + AI enhancement. Consult healthcare providers for personalized advice."
    else:
        prompt = f"""
Context:
{context_block}

User: {user_question}

Provide a helpful, accurate answer about menstrual/reproductive health. Be supportive and note consulting professionals.
Answer:
"""
        source = "AI"
        disclaimer = "AI-generated health information. Consult healthcare providers for personalized medical advice."

    try:
        resp = gem_model.generate_content(prompt)
        return resp.text.strip(), source, disclaimer
    except Exception:
        return "Sorry, I'm having trouble generating a response right now.", "Error", ""

def generate_followups(user_question, model, faiss_index, questions, gem_model, top_k=10):
    try:
        q_emb = model.encode([user_question]).astype("float32")
        D, I = faiss_index.search(q_emb, top_k)
        top_questions = [questions[i] for i in I[0] if i < len(questions)]
        if not top_questions or not gem_model:
            return []
        prompt = f"""
A user asked: "{user_question}"
Based on related topics {top_questions[:5]}, generate exactly 3 useful follow-up questions the user might ask next.
Return only the 3 questions, one per line.
"""
        resp = gem_model.generate_content(prompt)
        text = resp.text.strip()
        lines = [re.sub(r'^(\d+\.|[-*•])\s*', '', ln.strip()) for ln in text.splitlines()]
        out = [ln for ln in lines if ln and len(ln) > 15 and '?' in ln]
        return out[:3]
    except Exception:
        return []

# =========================
# Firebase helpers
# =========================
def save_chat_to_firebase(user_id, question, answer, source, disclaimer, db):
    try:
        ref = db.collection("chat_history").document(user_id).collection("sessions").document()
        ref.set({
            "question": question,
            "answer": answer,
            "source": source,
            "disclaimer": disclaimer,
            "timestamp": firestore.SERVER_TIMESTAMP
        })
    except Exception as e:
        st.error(f"Error saving chat: {e}")

def save_feedback_to_firebase(user_id, question, feedback_type, message, db):
    try:
        ref = db.collection("feedback").document(user_id).collection("entries").document()
        ref.set({
            "question": question,
            "feedback": feedback_type,
            "message": message,
            "timestamp": firestore.SERVER_TIMESTAMP
        })
    except Exception as e:
        st.error(f"Error saving feedback: {e}")

def load_chat_history(user_id, db):
    try:
        chats = db.collection("chat_history").document(user_id)\
                  .collection("sessions").order_by("timestamp")\
                  .limit(50).stream()
        hist = []
        for c in chats:
            d = c.to_dict()
            hist.append({
                "q": d.get("question", ""),
                "a": d.get("answer", ""),
                "timestamp": d.get("timestamp"),
                "source": d.get("source", "")
            })
        return hist
    except Exception as e:
        st.error(f"Error loading chat history: {e}")
        return []

# =========================
# Flask Auth Decorator
# =========================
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
        except Exception:
            return jsonify({'message': 'Token is invalid!'}), 401
        return f(*args, **kwargs)
    return decorated

# =========================
# Flask API Routes
# =========================
@flask_app.route('/api/auth/login', methods=['POST'])
def api_login():
    try:
        body = request.json or {}
        email = body.get('email')
        password = body.get('password')
        if not email or not password:
            return jsonify({'error': 'Email and password required'}), 400

        db, auth_client = initialize_firebase_for_api()
        if not auth_client:
            return jsonify({'error': 'Authentication service unavailable'}), 500

        user = auth_client.sign_in_with_email_and_password(email, password)
        token = jwt.encode({
            'user_id': user['localId'],
            'email': email,
            'exp': datetime.utcnow() + timedelta(days=30)
        }, flask_app.config['SECRET_KEY'])
        return jsonify({'message': 'Login successful', 'token': token, 'user_id': user['localId'], 'email': email})
    except Exception as e:
        msg = str(e).lower()
        if "invalid_password" in msg:
            return jsonify({'error': 'Invalid password'}), 401
        if "user_not_found" in msg:
            return jsonify({'error': 'User not found'}), 404
        return jsonify({'error': 'Login failed'}), 401

@flask_app.route('/api/auth/register', methods=['POST'])
def api_register():
    try:
        body = request.json or {}
        email = body.get('email')
        password = body.get('password')
        if not email or not password:
            return jsonify({'error': 'Email and password required'}), 400
        if len(password) < 6:
            return jsonify({'error': 'Password must be at least 6 characters'}), 400

        db, auth_client = initialize_firebase_for_api()
        if not auth_client:
            return jsonify({'error': 'Authentication service unavailable'}), 500

        auth_client.create_user_with_email_and_password(email, password)
        return jsonify({'message': 'Account created successfully'})
    except Exception as e:
        msg = str(e).lower()
        if "email_exists" in msg:
            return jsonify({'error': 'Email already exists'}), 409
        return jsonify({'error': 'Registration failed'}), 400

@flask_app.route('/api/ask', methods=['POST'])
@token_required
def api_ask_question():
    try:
        body = request.json or {}
        question = (body.get('question') or '').strip()
        conversation_history = body.get('conversation_history', [])
        if not question:
            return jsonify({'error': 'Question is required'}), 400

        gm = initialize_gemini_for_api()
        if not gm:
            return jsonify({'error': 'AI service unavailable'}), 500

        recent_questions = [
            t["content"] for t in conversation_history if t.get("role") == "user"
        ][-5:]

        if not in_scope_with_context(question, recent_questions, gm):
            return jsonify({
                'error': 'Out of scope',
                'message': "I specialize in women's health and menstrual wellness. Please ask questions related to periods, reproductive health, or women's wellness concerns."
            }), 400

        data_ready = prepare_embeddings_and_index()
        if data_ready[0] is None:
            return jsonify({'error': 'Database service unavailable'}), 500

        q_db, a_db, emb_db, idx = data_ready
        model = load_embedding_model_for_api()
        if not model:
            return jsonify({'error': 'Embedding service unavailable'}), 500

        matched = get_top_answers(question, model, emb_db, idx, q_db, a_db, k=3)
        answer, source, disclaimer = generate_comprehensive_answer(question, matched, conversation_history[-10:], gm)

        followups = generate_followups(question, model, idx, q_db, gm)

        db, _ = initialize_firebase_for_api()
        if db and hasattr(g, 'current_user'):
            try:
                save_chat_to_firebase(g.current_user, question, answer, source, disclaimer, db)
            except Exception:
                pass

        return jsonify({
            'question': question,
            'answer': answer,
            'source': source,
            'disclaimer': disclaimer,
            'followup_questions': followups,
            'matched_answers_count': len(matched)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@flask_app.route('/api/followup', methods=['POST'])
@token_required
def api_get_followups():
    try:
        body = request.json or {}
        question = (body.get('question') or '').strip()
        if not question:
            return jsonify({'error': 'Question is required'}), 400

        gm = initialize_gemini_for_api()
        model = load_embedding_model_for_api()
        if not gm or not model:
            return jsonify({'error': 'AI services unavailable'}), 500

        data_ready = prepare_embeddings_and_index()
        if data_ready[0] is None:
            return jsonify({'error': 'Database service unavailable'}), 500
        q_db, a_db, emb_db, idx = data_ready

        followups = generate_followups(question, model, idx, q_db, gm)
        return jsonify({'question': question, 'followup_questions': followups})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@flask_app.route('/api/scope-check', methods=['POST'])
def api_scope_check():
    try:
        body = request.json or {}
        question = (body.get('question') or '').strip()
        conv = body.get('conversation_history', [])
        if not question:
            return jsonify({'error': 'Question is required'}), 400
        gm = initialize_gemini_for_api()
        recent = [t["content"] for t in conv if t.get("role") == "user"][-5:]
        in_scope = in_scope_with_context(question, recent, gm)
        return jsonify({
            'question': question,
            'in_scope': in_scope,
            'scope_message': "Question is about women's health" if in_scope else 'Question is outside women\'s health scope'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# =========================
# Streamlit – Testing Dashboard
# =========================
def run_testing_dashboard():
    st.markdown("# 🧪 Testing Dashboard")
    st.markdown("### Comprehensive System Testing & Performance Analysis")

    test_results_file = "test_results.json"
    if not os.path.exists(test_results_file):
        st.warning("⚠️ test_results.json not found. Please run your test suite to generate it.")
        if st.button("🔄 Refresh"):
            st.rerun()
        return

    with open(test_results_file, "r") as f:
        test_results = json.load(f)

    st.success("✓ Test results loaded.")

    tabs = st.tabs([
        "📊 Overview", "🧠 Embedding Quality", "🎯 Tier Distribution",
        "🔍 Scope Detection", "⚡ Performance", "📈 Method Comparison", "💡 Live Demo"
    ])

    # ---- Overview
    with tabs[0]:
        st.markdown("## Test Results Overview")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Tests Completed", test_results.get('tests_completed', 6))
        with col2:
            sd = test_results.get('results', {}).get('scope_detection', {})
            if sd:
                acc = sd['metrics']['accuracy']
                st.metric("Scope Detection", f"{acc:.1f}%")
        with col3:
            perf = test_results.get('results', {}).get('performance', {})
            if perf:
                st.metric("Response Time", f"{perf.get('total_time_ms', 0):.0f}ms")
        with col4:
            td = test_results.get('results', {}).get('tier_distribution', {})
            if td:
                st.metric("CSV Coverage", f"{td['summary'].get('tier_1_pct', 0):.0f}%")

        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### ✓ Strengths")
            st.markdown("""
- High embedding quality (>0.87 for paraphrases)
- Fast response time (<2s)
- Strong scope detection
- Tiered system balances accuracy & flexibility
""")
        with c2:
            st.markdown("#### 📌 System Architecture")
            st.markdown("""
- **Model**: Sentence-BERT (all-MiniLM-L6-v2)  
- **Database**: 40K+ Q&A  
- **Search**: FAISS vector similarity  
- **LLM**: Gemini 2.x Flash  
""")

    # ---- Embedding Quality
    with tabs[1]:
        st.markdown("## 🧠 Neural Embedding Quality Evaluation")
        data = test_results.get('results', {}).get('embedding_quality', {})
        if data:
            summary = data['summary']
            df_summary = pd.DataFrame([
                {"Pair Type": "Exact Duplicates", "Avg Similarity": summary['exact'], "Expected": ">0.95"},
                {"Pair Type": "Paraphrases", "Avg Similarity": summary['paraphrase'], "Expected": ">0.80"},
                {"Pair Type": "Related Topics", "Avg Similarity": summary['related'], "Expected": "0.65–0.80"},
                {"Pair Type": "Different Topics", "Avg Similarity": summary['different'], "Expected": "<0.40"},
            ])
            st.dataframe(df_summary, use_container_width=True)
            fig = go.Figure(data=[go.Bar(
                x=list(summary.keys()),
                y=list(summary.values()),
                text=[f"{v:.3f}" for v in summary.values()],
                textposition='auto'
            )])
            fig.update_layout(title="Average Similarity by Pair Type", yaxis_range=[0,1.1], height=400)
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("📋 Detailed Test Cases"):
                st.dataframe(pd.DataFrame(data['details']), use_container_width=True)

    # ---- Tier Distribution
    with tabs[2]:
        st.markdown("## 🎯 Three-Tier Response System Analysis")
        data = test_results.get('results', {}).get('tier_distribution', {})
        if data:
            summary = data['summary']
            fig = go.Figure(data=[go.Pie(
                labels=['Tier 1 (CSV Only)', 'Tier 2 (CSV+AI)', 'Tier 3 (AI Only)'],
                values=[summary['tier_1'], summary['tier_2'], summary['tier_3']],
                hole=.3
            )])
            fig.update_layout(title="Query Distribution Across Tiers", height=400)
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("📋 View Query Details"):
                st.dataframe(pd.DataFrame(data['details']), use_container_width=True)

    # ---- Scope Detection
    with tabs[3]:
        st.markdown("## 🔍 Scope Detection Performance")
        data = test_results.get('results', {}).get('scope_detection', {})
        if data:
            cm = data['confusion_matrix']
            metrics = data['metrics']
            c1, c2 = st.columns(2)
            with c1:
                cm_data = [[cm['tp'], cm['fn']], [cm['fp'], cm['tn']]]
                fig = go.Figure(data=go.Heatmap(
                    z=cm_data,
                    x=['Predicted IN', 'Predicted OUT'],
                    y=['Actual IN', 'Actual OUT'],
                    colorscale='Blues',
                    showscale=False
                ))
                fig.update_layout(height=400, title="Confusion Matrix")
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                dfm = pd.DataFrame([
                    {"Metric": "Accuracy", "Value": f"{metrics['accuracy']:.1f}%"},
                    {"Metric": "Precision", "Value": f"{metrics['precision']:.1f}%"},
                    {"Metric": "Recall", "Value": f"{metrics['recall']:.1f}%"},
                    {"Metric": "F1-Score", "Value": f"{metrics['f1_score']:.1f}%"},
                ])
                st.dataframe(dfm, use_container_width=True, hide_index=True)

    # ---- Performance
    with tabs[4]:
        st.markdown("## ⚡ System Performance Benchmarks")
        perf = test_results.get('results', {}).get('performance', {})
        if perf:
            comps = {
                'Embedding Generation': perf['embedding_time_ms'],
                'FAISS Search': perf['search_time_ms'],
                'LLM Generation': perf['llm_time_ms'],
                'Firebase Save (est)': 200
            }
            fig = go.Figure(data=[go.Bar(
                x=list(comps.keys()),
                y=list(comps.values()),
                text=[f"{v:.1f}ms" for v in comps.values()],
                textposition='auto'
            )])
            fig.add_hline(y=2000, line_dash="dash", line_color="red", annotation_text="Target: 2000ms")
            fig.update_layout(title="Component Latency", height=400)
            st.plotly_chart(fig, use_container_width=True)

            c1, c2, c3, c4 = st.columns(4)
            with c1: st.metric("Total Time", f"{perf['total_time_ms']:.0f}ms")
            with c2: st.metric("Embedding", f"{perf['embedding_time_ms']:.1f}ms")
            with c3: st.metric("Search", f"{perf['search_time_ms']:.1f}ms")
            with c4: st.metric("LLM", f"{perf['llm_time_ms']:.0f}ms")

            if perf.get('target_met'):
                st.success("✓ Performance target met (< 2000ms).")
            else:
                st.warning("⚠️ Response time exceeds target of 2000ms.")

    # ---- Method Comparison
    with tabs[5]:
        st.markdown("## 📈 Deep Learning vs Classical Methods")
        mc = test_results.get('results', {}).get('method_comparison', {})
        if mc:
            methods = list(mc.keys())
            precisions = [mc[m]['Precision'] for m in methods]
            recalls = [mc[m]['Recall'] for m in methods]
            f1s = [mc[m]['F1-Score'] for m in methods]

            fig = go.Figure(data=[
                go.Bar(name='Precision', x=methods, y=precisions),
                go.Bar(name='Recall', x=methods, y=recalls),
                go.Bar(name='F1-Score', x=methods, y=f1s),
            ])
            fig.update_layout(barmode='group', title="Method Performance", height=480)
            st.plotly_chart(fig, use_container_width=True)

            df = pd.DataFrame([
                {"Method": m, "Type": mc[m]['Method'],
                 "Precision": f"{mc[m]['Precision']:.1f}%",
                 "Recall": f"{mc[m]['Recall']:.1f}%",
                 "F1-Score": f"{mc[m]['F1-Score']:.1f}%"} for m in methods
            ])
            st.dataframe(df, use_container_width=True, hide_index=True)

    # ---- Live Demo
    with tabs[6]:
        st.markdown("## 💡 Live Testing Interface")
        model = load_embedding_model()
        gm = initialize_gemini()
        data_ready = prepare_embeddings_and_index()
        if not (model and data_ready[0] is not None):
            st.error("Could not load models/index.")
            return
        q_db, a_db, emb_db, idx = data_ready

        test_query = st.text_input("Enter a test query:", placeholder="e.g., What helps with period cramps?")
        if st.button("🔍 Test Query", type="primary"):
            if not test_query:
                st.warning("Please enter a query.")
            else:
                with st.spinner("Processing..."):
                    t0 = time.time()
                    t1 = time.time()
                    q_emb = model.encode([test_query])[0]
                    embed_ms = (time.time() - t1) * 1000

                    t2 = time.time()
                    D, I = idx.search(q_emb.reshape(1, -1).astype('float32'), k=3)
                    search_ms = (time.time() - t2) * 1000

                    similarity = 1 - D[0][0] / 2
                    if similarity >= 0.85:
                        tier = "Tier 1 (CSV Only)"; color = "#00C851"
                    elif similarity >= 0.75:
                        tier = "Tier 2 (CSV+AI)"; color = "#ffbb33"
                    else:
                        tier = "Tier 3 (AI Only)"; color = "#ff4444"
                    total_ms = (time.time() - t0) * 1000

                    c1, c2, c3 = st.columns(3)
                    with c1: st.metric("Similarity", f"{similarity:.3f}")
                    with c2: st.markdown(f"<h4 style='color:{color};'>{tier}</h4>", unsafe_allow_html=True)
                    with c3: st.metric("Response Time", f"{total_ms:.1f}ms")

                    st.markdown("### 🎯 Best Match")
                    st.info(q_db[I[0][0]])
                    best_ans = a_db[I[0][0]]
                    st.success(best_ans if len(best_ans) <= 400 else best_ans[:400] + "…")

                    st.markdown("---")
                    st.markdown("### ⚡ Performance Breakdown")
                    df_perf = pd.DataFrame({
                        'Component': ['Embedding', 'FAISS Search', 'Total'],
                        'Time (ms)': [embed_ms, search_ms, total_ms]
                    })
                    st.dataframe(df_perf, use_container_width=True, hide_index=True)

# =========================
# Streamlit – Chat Assistant UI
# =========================
def clear_input_state():
    for k in ["user_input", "process_followup", "followup_question", "last_processed_question"]:
        if k in st.session_state:
            st.session_state[k] = ""

def run_chat_assistant():
    st.markdown('<h1 class="main-header">🏥 Women\'s Health Assistant</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #666;">Your trusted companion for menstrual health and reproductive wellness questions</p>', unsafe_allow_html=True)

    # Init session state
    for key, default in [
        ("user_input", ""), ("pending_input", None), ("conv_history", []),
        ("feedback_store", []), ("feedback_given", False), ("last_asked", None),
        ("show_history", False), ("process_followup", False), ("followup_question", ""),
        ("pending_followup", None), ("last_processed_question", "")
    ]:
        if key not in st.session_state:
            st.session_state[key] = default

    # Sidebar auth
    with st.sidebar:
        st.markdown("### User Account")
        db, auth_client = initialize_firebase()
        if "user" not in st.session_state:
            login_ui(db, auth_client)
        else:
            user_email = st.session_state.get("user_email", "User")
            st.success(f"Welcome, {user_email}!")
            if st.button("Logout", use_container_width=True):
                for k in ["user", "user_email", "conv_history", "feedback_store"]:
                    st.session_state.pop(k, None)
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
                uq = len([t for t in st.session_state["conv_history"] if t["role"] == "user"])
                st.metric("Questions Asked", uq)

    if "user" not in st.session_state:
        st.info("Please login or create an account in the sidebar to start chatting!")
        return

    # Core services
    db, _ = initialize_firebase()
    gm = initialize_gemini()

    def process_question(question_text: str):
        recent = [t["content"] for t in st.session_state['conv_history'] if t["role"] == "user"][-5:]
        if not in_scope_with_context(question_text, recent, gm):
            st.warning("I specialize in women's health and menstrual wellness. Please ask related questions.")
            return False

        data_ready = prepare_embeddings_and_index()
        if data_ready[0] is None:
            st.error("Failed to prepare Q&A database."); return False

        questions, answers, embeddings, idx = data_ready
        model = load_embedding_model()
        if not model:
            st.error("Embedding model unavailable."); return False

        with st.spinner("Processing your question..."):
            st.session_state['conv_history'].append({"role": "user", "content": question_text})
            matched = get_top_answers(question_text, model, embeddings, idx, questions, answers, k=3)
            answer, source, disclaimer = generate_comprehensive_answer(
                question_text, matched, st.session_state['conv_history'][-10:], gm
            )
            st.session_state['conv_history'].append({
                "role": "assistant", "content": answer, "source": source, "disclaimer": disclaimer
            })
            st.session_state["feedback_given"] = False
            if db and "user" in st.session_state:
                user_id = st.session_state["user"]["localId"]
                save_chat_to_firebase(user_id, question_text, answer, source, disclaimer, db)
        return True

    # Pending follow-up
    # Handle follow-up question after rerun cycle properly
        if st.session_state.get("process_followup") and st.session_state.get("followup_question"):
            fq = st.session_state["followup_question"]
            st.session_state["process_followup"] = False
            st.toast(f"Processing follow-up: {fq}", icon="💬")

            if process_question(fq):
                clear_input_state()
                st.rerun()

    


    # Input bar
    c1, c2 = st.columns([4,1])
    with c1:
        user_input = st.text_input(
            "Ask your question about women's health:",
            value="", key="main_input",
            placeholder="e.g., What helps with period cramps? Is spotting normal?"
        )
    with c2:
        st.markdown("<br>", unsafe_allow_html=True)
        ask = st.button("Ask", use_container_width=True, type="primary")

    if user_input.strip() and ask:
        if process_question(user_input.strip()):
            st.rerun()

    # Conversation render
    if st.session_state['conv_history']:
        st.markdown("### Conversation")
        recent_hist = st.session_state['conv_history'][-20:]
        for turn in recent_hist:
            if turn['role'] == "user":
                st.markdown(f"<div class='chat-message user-message'><strong>You:</strong> {turn['content']}</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='chat-message assistant-message'><strong>Assistant:</strong> {turn['content']}</div>", unsafe_allow_html=True)
                source = turn.get('source', 'Unknown')
                disclaimer = turn.get('disclaimer', '')
                color = {"CSV":"#4CAF50","CSV+AI":"#FF9800","AI":"#2196F3"}.get(source,"#666")
                st.markdown(f"<small style='color:{color};font-weight:bold;'>Source: {source}</small>", unsafe_allow_html=True)
                if disclaimer:
                    st.markdown(f"<div><small style='color:#666;font-style:italic;'>{disclaimer}</small></div>", unsafe_allow_html=True)

        # Feedback row for last assistant response
        if recent_hist and recent_hist[-1]['role'] == "assistant":
            st.markdown("---")
            a1, a2, a3, a4, a5 = st.columns([1,1,2,2,2])
            if a1.button("👍", help="This was helpful") and not st.session_state["feedback_given"]:
                st.session_state["feedback_store"].append(("helpful","thumbs_up"))
                st.session_state["feedback_given"] = True
                if db and "user" in st.session_state:
                    uid = st.session_state["user"]["localId"]
                    save_feedback_to_firebase(uid, user_input, "positive", "", db)
                st.success("Thanks!")
            if a2.button("👎", help="This could be better") and not st.session_state["feedback_given"]:
                st.session_state["feedback_store"].append(("needs_improvement","thumbs_down"))
                st.session_state["feedback_given"] = True
                if db and "user" in st.session_state:
                    uid = st.session_state["user"]["localId"]
                    save_feedback_to_firebase(uid, user_input, "negative", "", db)
                st.info("Thanks for the feedback!")
            fb_text = a3.text_input("Additional feedback:", placeholder="How can we improve?", key="feedback_input")
            if fb_text and not st.session_state["feedback_given"]:
                st.session_state["feedback_store"].append(("text_feedback", fb_text))
                st.session_state["feedback_given"] = True
                if db and "user" in st.session_state:
                    uid = st.session_state["user"]["localId"]
                    save_feedback_to_firebase(uid, user_input, "text", fb_text, db)
                st.success("Feedback saved!")
            if a4.button("Ask Another Question", use_container_width=True):
                clear_input_state(); st.rerun()
            if a5.button("Copy Last Response", use_container_width=True):
                last_resp = recent_hist[-1]['content']
                st.code(last_resp, language=None); st.success("Response shown above for copy.")

        # Follow-up suggestions
        if gm:
            last_user_q = None
            for t in reversed(st.session_state['conv_history']):
                if t['role'] == "user":
                    last_user_q = t['content']; break
            if last_user_q:
                data_ready = prepare_embeddings_and_index()
                if data_ready[0] is not None:
                    questions, answers, embeddings, idx = data_ready
                    model = load_embedding_model()
                    if model:
                        fols = generate_followups(last_user_q, model, idx, questions, gm)
                        if fols:
                            st.markdown("---")
                            st.markdown("### You might also want to know:")
                            for i, fq in enumerate(fols, start=1):
                                 st.markdown(f"**{i}. {fq}**")


    # Chat History
    db, _ = initialize_firebase()
    if st.session_state["show_history"] and db and "user" in st.session_state:
        st.markdown("---")
        st.markdown("### Previous Conversations")
        uid = st.session_state["user"]["localId"]
        hist = load_chat_history(uid, db)
        if hist:
            with st.expander(f"View {len(hist)} previous conversations"):
                for i, chat in enumerate(reversed(hist[-20:]), 1):
                    ts = "Recently" if not chat.get("timestamp") else chat["timestamp"]
                    st.markdown(f"**Q{i}:** {chat['q']}")
                    st.markdown(f"**A{i}:** {chat['a'][:200]}{'...' if len(chat['a'])>200 else ''}")
                    st.markdown(f"*Source: {chat.get('source','Unknown')} – {ts}*")
                    st.markdown("---")
        else:
            st.info("No previous conversations found.")

    # Footer
    st.markdown("---")
    st.markdown("""
<div style='text-align:center;color:#666;font-size:0.8rem;'>
Made with care for women's health and wellness<br>
This assistant provides information, not medical diagnosis.<br>
Always consult healthcare professionals for personalized medical advice.
</div>
""", unsafe_allow_html=True)

# =========================
# Streamlit Auth UI (uses Pyrebase)
# =========================
def login_ui(db, auth_client):
    st.subheader(" Login / Sign Up")
    if not auth_client:
        st.error("Authentication service not available. Check Firebase config files.")
        st.info("""
1) Place `firebase_admin_config.json` (service account)  
2) Place `firebase_config.json` (web config)  
3) Enable Email/Password Auth in Firebase Console
""")
        return False

    tab1, tab2 = st.tabs(["Login", "Sign Up"])
    with tab1:
        st.markdown("### Login to your account")
        email = st.text_input("Email", key="login_email", placeholder="Enter your email")
        password = st.text_input("Password", type="password", key="login_password", placeholder="Enter your password")
        c1, c2 = st.columns(2)
        with c1:
            if st.button(" Login", use_container_width=True):
                if not email or not password:
                    st.warning("Please enter both email and password"); return False
                with st.spinner("Signing in..."):
                    try:
                        user = auth_client.sign_in_with_email_and_password(email, password)
                        st.session_state["user"] = user
                        st.session_state["user_email"] = email
                        st.success(f"Welcome back, {email}!")
                        time.sleep(0.5); st.rerun()
                    except Exception as e:
                        em = str(e).lower()
                        if "invalid_password" in em or "wrong-password" in em:
                            st.error("Incorrect password.")
                        elif "user_not_found" in em or "email_not_found" in em:
                            st.error("No account found. Please sign up.")
                        elif "too_many_requests" in em:
                            st.error("Too many attempts. Try later.")
                        elif "user-disabled" in em:
                            st.error("This account has been disabled.")
                        else:
                            st.error(f"Login failed: {em}")
        with c2:
            if st.button("Reset Password", use_container_width=True):
                if not email:
                    st.warning("Enter your email first")
                else:
                    try:
                        auth_client.send_password_reset_email(email)
                        st.success(f"Password reset email sent to {email}")
                    except Exception as e:
                        st.error(f"Error sending reset email: {e}")

    with tab2:
        st.markdown("### Create new account")
        new_email = st.text_input("Email", key="signup_email", placeholder="Enter your email")
        new_password = st.text_input("Password", type="password", key="signup_password", placeholder="Choose a strong password (6+ chars)")
        confirm_password = st.text_input("Confirm Password", type="password", key="confirm_password", placeholder="Confirm your password")
        if st.button("📝 Create Account", use_container_width=True):
            if not new_email or not new_password or not confirm_password:
                st.warning("Please fill in all fields")
            elif new_password != confirm_password:
                st.error("Passwords don't match!")
            elif len(new_password) < 6:
                st.error("Password must be at least 6 characters long")
            else:
                with st.spinner("Creating account..."):
                    try:
                        auth_client.create_user_with_email_and_password(new_email, new_password)
                        st.success("Account created! Please login.")
                    except Exception as e:
                        em = str(e).lower()
                        if "email_exists" in em or "email-already-in-use" in em:
                            st.error("Email already in use.")
                        elif "weak_password" in em or "weak-password" in em:
                            st.error("Password too weak.")
                        elif "invalid_email" in em or "invalid-email" in em:
                            st.error("Invalid email address.")
                        else:
                            st.error(f"Signup failed: {em}")
    return False

# =========================
# Runner (Flask thread + Streamlit)
# =========================
def run_flask_app():
    flask_app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)

def main():
    st.set_page_config(
        page_title="Women's Health Assistant",
        page_icon="🏥",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Simple CSS
    st.markdown("""
<style>
.main-header { text-align:center; color:#FF69B4; font-size:2.5rem; font-weight:bold; margin-bottom:1rem; }
.chat-message { padding:1rem; border-radius:10px; margin:0.5rem 0; }
.user-message { color:white; border-left:4px solid #2196F3; }
.assistant-message { color:white; border-left:4px solid #9C27B0; }
</style>
""", unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### 🎛️ Application Mode")
        app_mode = st.radio("Select Mode:", ["💬 Chat Assistant", "🧪 Testing Dashboard"])

    # Ensure shared resources warm-up (optional but handy)
    prepare_embeddings_and_index()
    initialize_firebase_for_api()
    initialize_gemini_for_api()

    if app_mode == "🧪 Testing Dashboard":
        run_testing_dashboard()
    else:
        run_chat_assistant()

def run_streamlit_and_flask():
    # start Flask in background thread
    t = threading.Thread(target=run_flask_app, daemon=True)
    t.start()
    # run Streamlit app
    main()

# Entry
if __name__ == "__main__":
    import sys
    # If launched via `streamlit run`, Streamlit owns the loop but we can still spin Flask
    if 'streamlit' in sys.modules:
        run_streamlit_and_flask()
    else:
        # Flask-only run (for debugging APIs)
        flask_app.run(host='0.0.0.0', port=5000, debug=True)
