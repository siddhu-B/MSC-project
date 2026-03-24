from flask import Flask, render_template, redirect, url_for, request, flash, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin, LoginManager, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import os
import nltk
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime

# ── Initialize Flask app ──────────────────────────────────────────────────────
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_secure_secret_key_here'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Create required directories
os.makedirs(os.path.join('static', 'temp'), exist_ok=True)
os.makedirs(os.path.join('static', 'ISL_Gifs'), exist_ok=True)

# Initialize extensions
db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'index'   # FIX 1: was pointing to 'login' (a POST-only route)

# Download NLTK resources
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)


# ── Database Models ───────────────────────────────────────────────────────────
class User(db.Model, UserMixin):
    id         = db.Column(db.Integer, primary_key=True)
    username   = db.Column(db.String(80),  unique=True, nullable=False)
    email      = db.Column(db.String(120), unique=True, nullable=False)
    password   = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    histories  = db.relationship('SpeechHistory', backref='user', lazy=True)


class SpeechHistory(db.Model):
    id        = db.Column(db.Integer, primary_key=True)
    user_id   = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    text      = db.Column(db.String(500), nullable=False)
    gif_path  = db.Column(db.String(200))
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)


# ── ISL GIF Phrase List ───────────────────────────────────────────────────────
isl_gif_phrases = [
    'any questions', 'are you angry', 'are you busy', 'are you hungry', 'are you sick', 'be careful',
    'can we meet tomorrow', 'did you book tickets', 'did you finish homework', 'do you go to office',
    'do you have money', 'do you want something to drink', 'do you want tea or coffee', 'do you watch TV',
    'dont worry', 'flower is beautiful', 'good afternoon', 'good evening', 'good morning', 'good night',
    'good question', 'had your lunch', 'happy journey', 'hello what is your name',
    'how many people are there in your family', 'i am a clerk', 'i am bore doing nothing', 'i am fine',
    'i am sorry', 'i am thinking', 'i am tired', 'i dont understand anything', 'i go to a theatre',
    'i love to shop', 'i had to say something but i forgot', 'i have headache', 'i like pink colour',
    'i live in nagpur', 'lets go for lunch', 'my mother is a homemaker', 'my name is john',
    'nice to meet you', 'no smoking please', 'open the door', 'please call me later',
    'please clean the room', 'please give me your pen', 'please use dustbin dont throw garbage',
    'please wait for sometime', 'shall I help you', 'shall we go together tomorrow',
    'sign language interpreter', 'sit down', 'stand up', 'take care', 'there was traffic jam',
    'wait I am thinking', 'what are you doing', 'what is the problem', 'what is todays date',
    'what is your father do', 'what is your job', 'what is your mobile number', 'what is your name',
    'whats up', 'when is your interview', 'when we will go', 'where do you stay',
    'where is the bathroom', 'where is the police station', 'you are wrong',
    'address', 'agra', 'ahemdabad', 'all', 'april', 'assam', 'august', 'australia', 'badoda',
    'banana', 'banaras', 'banglore', 'bihar', 'bridge', 'cat', 'chandigarh', 'chennai',
    'christmas', 'church', 'clinic', 'coconut', 'crocodile', 'dasara', 'deaf', 'december',
    'deer', 'delhi', 'dollar', 'duck', 'february', 'friday', 'fruits', 'glass', 'grapes',
    'gujrat', 'hello', 'hindu', 'hyderabad', 'india', 'january', 'jesus', 'job', 'july',
    'karnataka', 'kerala', 'krishna', 'litre', 'mango', 'may', 'mile', 'monday', 'mumbai',
    'museum', 'muslim', 'nagpur', 'october', 'orange', 'pakistan', 'pass', 'police station',
    'post office', 'pune', 'punjab', 'rajasthan', 'ram', 'restaurant', 'saturday', 'september',
    'shop', 'sleep', 'southafrica', 'story', 'sunday', 'tamil nadu', 'temperature', 'temple',
    'thursday', 'toilet', 'tuesday', 'village', 'wednesday', 'weight', 'what', 'where', 'you', 'your',
    'capital a', 'capital b', 'capital c', 'capital d', 'capital e', 'capital f', 'capital g',
    'capital h', 'capital i', 'capital j', 'capital k', 'capital l', 'capital m', 'capital n',
    'capital o', 'capital p', 'capital q', 'capital r', 'capital s', 'capital t', 'capital u',
    'capital v', 'capital w', 'capital x', 'capital y', 'capital z'
]

# Build TF-IDF vectors once at startup
vectorizer        = TfidfVectorizer()
gif_phrase_vectors = vectorizer.fit_transform(isl_gif_phrases)


# ── Flask-Login user loader ───────────────────────────────────────────────────
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# ── GIF Matching Logic ────────────────────────────────────────────────────────
def find_best_match(text):
    """
    Three-pass matching:
      1. Direct phrase containment  (e.g. "good morning" inside spoken text)
      2. Any single-word overlap
      3. TF-IDF cosine similarity fallback (threshold 0.3)
    """
    try:
        text = text.lower().strip()

        # Pass 1 – exact phrase match
        for phrase in isl_gif_phrases:
            if phrase.lower() in text:
                return phrase

        # Pass 2 – single word overlap
        words = text.split()
        for phrase in isl_gif_phrases:
            if any(w in phrase.lower().split() for w in words):
                return phrase

        # Pass 3 – cosine similarity
        text_vector  = vectorizer.transform([text])
        similarities = cosine_similarity(text_vector, gif_phrase_vectors)
        best_idx     = similarities.argmax()
        if similarities[0][best_idx] > 0.3:
            return isl_gif_phrases[best_idx]

        return None
    except Exception as e:
        print(f"[find_best_match] error: {e}")
        return None


def build_gif_response(text):
    """
    Given recognized text, return (gif_url_or_None, matched_phrase_or_None).
    Does NOT use gTTS — removed broken import.
    """
    best_match = find_best_match(text)
    gif_path   = None

    if best_match:
        gif_filename = f'{best_match}.gif'
        full_path    = os.path.join(app.root_path, 'static', 'ISL_Gifs', gif_filename)
        if os.path.exists(full_path):
            gif_path = url_for('static', filename=f'ISL_Gifs/{gif_filename}')
        else:
            print(f"[build_gif_response] GIF file missing: {full_path}")

    return gif_path, best_match


# ── Temp-file cleanup helper ──────────────────────────────────────────────────
def cleanup_temp_files():
    temp_dir     = os.path.join(app.root_path, 'static', 'temp')
    current_time = datetime.utcnow().timestamp()
    for filename in os.listdir(temp_dir):
        fp = os.path.join(temp_dir, filename)
        if os.path.isfile(fp) and current_time - os.path.getctime(fp) > 3600:
            try:
                os.remove(fp)
            except Exception as e:
                print(f"[cleanup] error removing {filename}: {e}")


# ── Before-request hook ───────────────────────────────────────────────────────
@app.before_request
def before_request():
    if current_user.is_authenticated:
        cleanup_temp_files()


# ════════════════════════════════════════════════════════════════════════════════
#  PAGE ROUTES
# ════════════════════════════════════════════════════════════════════════════════

@app.route('/')
def index():
    """Landing / login page."""
    return render_template('index.html')


@app.route('/predict')
@login_required
def predict():
    """Main converter page (shown after login)."""
    return render_template('predict.html')


# ════════════════════════════════════════════════════════════════════════════════
#  AUTH API ROUTES  (all return JSON — called by frontend fetch/AJAX)
# ════════════════════════════════════════════════════════════════════════════════

@app.route('/register', methods=['POST'])
def register():
    try:
        data = request.get_json()

        if not all(k in data for k in ['username', 'email', 'password']):
            return jsonify({'error': 'Missing required fields'}), 400
        if '@' not in data['email'] or '.' not in data['email']:
            return jsonify({'error': 'Invalid email format'}), 400
        if len(data['username']) < 3:
            return jsonify({'error': 'Username must be at least 3 characters'}), 400
        if len(data['password']) < 6:
            return jsonify({'error': 'Password must be at least 6 characters'}), 400
        if User.query.filter_by(email=data['email']).first():
            return jsonify({'error': 'Email already registered'}), 400
        if User.query.filter_by(username=data['username']).first():
            return jsonify({'error': 'Username already taken'}), 400

        new_user = User(
            username = data['username'],
            email    = data['email'],
            password = generate_password_hash(data['password'])
        )
        db.session.add(new_user)
        db.session.commit()
        return jsonify({'success': True, 'message': 'Registration successful'}), 201

    except Exception as e:
        db.session.rollback()
        print(f"[register] error: {e}")
        return jsonify({'error': 'Registration failed. Please try again.'}), 500


@app.route('/login', methods=['POST'])
def login():
    try:
        data = request.get_json()

        if not all(k in data for k in ['email', 'password']):
            return jsonify({'error': 'Missing required fields'}), 400

        user = User.query.filter_by(email=data['email']).first()
        if user and check_password_hash(user.password, data['password']):
            login_user(user, remember=True)
            return jsonify({
                'success':      True,
                'message':      'Login successful',
                'username':     user.username,
                'redirect_url': url_for('predict')
            }), 200

        return jsonify({'error': 'Invalid email or password'}), 401

    except Exception as e:
        print(f"[login] error: {e}")
        return jsonify({'error': 'Login failed. Please try again.'}), 500


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return jsonify({'success': True, 'redirect_url': url_for('index')}), 200


# ════════════════════════════════════════════════════════════════════════════════
#  CORE API ROUTES
# ════════════════════════════════════════════════════════════════════════════════

# FIX 2 & 3:
# /process_text now accepts text from the browser's webkitSpeechRecognition
# (the old /run_assistant tried to open a server-side microphone — that NEVER
#  works in a web app because the server has no mic access to the user's device).
# The browser captures audio, converts it to text, then POSTs the text here.

@app.route('/process_text', methods=['POST'])
@login_required
def process_text():
    """
    Receive text recognised by the browser's Web Speech API and return a GIF.

    Request JSON : { "text": "good morning" }
    Response JSON: { "success": true, "text": "...", "gif_path": "...",
                     "matched_phrase": "...", "timestamp": "..." }
    """
    try:
        data = request.get_json()
        if not data or 'text' not in data:
            return jsonify({'error': 'No text provided'}), 400

        text = data['text'].strip().lower()
        if not text:
            return jsonify({'error': 'Empty text received'}), 400

        gif_path, matched_phrase = build_gif_response(text)

        # Save to history
        entry = SpeechHistory(
            user_id  = current_user.id,
            text     = text,
            gif_path = gif_path
        )
        db.session.add(entry)
        db.session.commit()

        if gif_path:
            return jsonify({
                'success':        True,
                'text':           text,
                'gif_path':       gif_path,
                'matched_phrase': matched_phrase,
                'timestamp':      datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')
            }), 200
        else:
            # Matched a phrase but the .gif file is not on disk yet
            return jsonify({
                'success':        False,
                'text':           text,
                'matched_phrase': matched_phrase,
                'error':          f'GIF file for "{matched_phrase}" not found in /static/ISL_Gifs/'
            }), 200

    except Exception as e:
        db.session.rollback()
        print(f"[process_text] error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/get_history')
@login_required
def get_history():
    try:
        rows = (SpeechHistory.query
                .filter_by(user_id=current_user.id)
                .order_by(SpeechHistory.timestamp.desc())
                .limit(10).all())

        return jsonify({
            'success': True,
            'history': [{
                'id':        h.id,
                'text':      h.text,
                'gif_path':  h.gif_path,
                'timestamp': h.timestamp.strftime('%Y-%m-%d %H:%M:%S')
            } for h in rows]
        }), 200

    except Exception as e:
        print(f"[get_history] error: {e}")
        return jsonify({'error': 'Failed to fetch history'}), 500


# ── Error handlers ────────────────────────────────────────────────────────────
@app.errorhandler(404)
def not_found_error(error):
    return jsonify({'error': 'Resource not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    db.session.rollback()
    return jsonify({'error': 'Internal server error'}), 500


# ── App entry point ───────────────────────────────────────────────────────────
if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        os.makedirs(os.path.join(app.root_path, 'static', 'temp'),     exist_ok=True)
        os.makedirs(os.path.join(app.root_path, 'static', 'ISL_Gifs'), exist_ok=True)
        cleanup_temp_files()
    app.run(debug=True, host='0.0.0.0', port=5000)