from flask import Flask, render_template, redirect, url_for, request, flash, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
from flask_login import UserMixin, LoginManager, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from sqlalchemy.exc import IntegrityError
import speech_recognition as sr
import string
import os
from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, SubmitField, BooleanField
from wtforms.validators import DataRequired, Email, EqualTo
import nltk
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_secret_key' # Replace with a strong, randomly generated key
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///site.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# Download NLTK resources (you only need to do this once)
nltk.download('punkt')
nltk.download('stopwords')

# Define Flask Forms
class SignupForm(FlaskForm):
    username = StringField('Username', validators=[DataRequired()])
    email = StringField('Email', validators=[DataRequired(), Email()])
    password = PasswordField('Password', validators=[DataRequired()])
    confirm_password = PasswordField('Confirm Password', validators=[DataRequired(), EqualTo('password')])
    submit = SubmitField('Sign Up')


class LoginForm(FlaskForm):
    email = StringField('Email', validators=[DataRequired(), Email()])
    password = PasswordField('Password', validators=[DataRequired()])
    remember = BooleanField('Remember Me')
    submit = SubmitField('Login')


# User Model
class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(20), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(60), nullable=False)


# Flask Login Manager Loader
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# Routes
@app.route('/')
def home():
    return render_template('home.html')


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    form = SignupForm()
    if form.validate_on_submit():
        hashed_password = generate_password_hash(form.password.data)
        new_user = User(username=form.username.data, email=form.email.data, password=hashed_password)
        try:
            db.session.add(new_user)
            db.session.commit()
            flash('Account created successfully! You can now log in.', 'success')
            return redirect(url_for('login'))
        except IntegrityError:
            db.session.rollback()
            flash('Email address already exists. Please use a different email.', 'danger')
    return render_template('signup.html', form=form)


@app.route('/login', methods=['GET', 'POST'])
def login():
    form = LoginForm()
    if form.validate_on_submit():
        email = form.email.data
        password = form.password.data
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password, password):
            login_user(user, remember=form.remember.data)
            return redirect(url_for('assistant'))
        else:
            flash('Login unsuccessful. Please check email and password.', 'danger')
    return render_template('login.html', form=form)


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('home'))


@app.route('/assistant')
@login_required
def assistant():
    return render_template('assistant.html')


# --- GIF Selection Logic --- 
isl_gif_phrases = [
    'any questions', 'are you angry', 'are you busy', 'are you hungry', 'are you sick', 'be careful',
    'can we meet tomorrow', 'did you book tickets', 'did you finish homework', 'do you go to office',
    'do you have money', 'do you want something to drink', 'do you want tea or coffee', 'do you watch TV',
    'dont worry', 'flower is beautiful', 'good afternoon', 'good evening', 'good morning', 'good night',
    'good question', 'had your lunch', 'happy journey', 'hello what is your name', 'how many people are there in your family',
    'i am a clerk', 'i am bore doing nothing', 'i am fine', 'i am sorry', 'i am thinking', 'i am tired',
    'i dont understand anything', 'i go to a theatre', 'i love to shop', 'i had to say something but i forgot',
    'i have headache', 'i like pink colour', 'i live in nagpur', 'lets go for lunch', 'my mother is a homemaker',
    'my name is john', 'nice to meet you', 'no smoking please', 'open the door', 'please call me later',
    'please clean the room', 'please give me your pen', 'please use dustbin dont throw garbage', 'please wait for sometime',
    'shall I help you', 'shall we go together tomorrow', 'sign language interpreter', 'sit down', 'stand up',
    'take care', 'there was traffic jam', 'wait I am thinking', 'what are you doing', 'what is the problem',
    'what is todays date', 'what is your father do', 'what is your job', 'what is your mobile number', 'what is your name',
    'whats up', 'when is your interview', 'when we will go', 'where do you stay', 'where is the bathroom',
    'where is the police station', 'you are wrong', 'address', 'agra', 'ahemdabad', 'all', 'april', 'assam', 'august',
    'australia', 'badoda', 'banana', 'banaras', 'banglore', 'bihar', 'bridge', 'cat', 'chandigarh', 'chennai',
    'christmas', 'church', 'clinic', 'coconut', 'crocodile', 'dasara', 'deaf', 'december', 'deer', 'delhi', 'dollar',
    'duck', 'february', 'friday', 'fruits', 'glass', 'grapes', 'gujrat', 'hello', 'hindu', 'hyderabad', 'india',
    'january', 'jesus', 'job', 'july', 'karnataka', 'kerala', 'krishna', 'litre', 'mango', 'may', 'mile', 'monday',
    'mumbai', 'museum', 'muslim', 'nagpur', 'october', 'orange', 'pakistan', 'pass', 'police station', 'post office',
    'pune', 'punjab', 'rajasthan', 'ram', 'restaurant', 'saturday', 'september', 'shop', 'sleep', 'southafrica',
    'story', 'sunday', 'tamil nadu', 'temperature', 'temple', 'thursday', 'toilet', 'tuesday', 'village', 'wednesday',
    'weight', 'what', 'where', 'you', 'your','capital a',
'capital b',
'capital c',
'capital d',
'capital e',
'capital f',
'capital g',
'capital h',
'capital i',
'capital j',
'capital k',
'capital l',
'capital m',
'capital n',
'capital o',
'capital p',
'capital q',
'capital r',
'capital s',
'capital t',
'capital u',
'capital v',
'capital w',
'capital x',
'capital y',
'capital z'
]

vectorizer = TfidfVectorizer()
gif_phrase_vectors = vectorizer.fit_transform(isl_gif_phrases)

num_clusters = min(3, len(isl_gif_phrases))
kmeans = KMeans(n_clusters=num_clusters, random_state=0)
kmeans.fit(gif_phrase_vectors)

def find_best_gif_cosine(user_text):
    """Finds the most similar GIF phrase using cosine similarity."""
    user_text_vector = vectorizer.transform([user_text])
    similarities = cosine_similarity(user_text_vector, gif_phrase_vectors)
    most_similar_index = similarities.argmax()
    return isl_gif_phrases[most_similar_index]

def find_best_gif_clustering(user_text):
    """Finds a GIF using KMeans clustering."""
    user_text_vector = vectorizer.transform([user_text])
    cluster_label = kmeans.predict(user_text_vector)[0]

    # Define your mapping from cluster labels to GIF categories
    cluster_to_category = {
        0: ['greetings', 'emotions'],
        1: ['questions', 'requests'],
        2: ['locations', 'people'] 
    }

    gif_category = cluster_to_category.get(cluster_label, [])
    gif_filename = None
    for phrase in isl_gif_phrases:
        if any(keyword in phrase for keyword in gif_category):
            gif_filename = f'{phrase}.gif'
            break
    return gif_filename

def find_best_gif_keyword(user_text):
    """Finds a GIF based on simple keyword matching."""
    for phrase in isl_gif_phrases:
        if phrase in user_text:
            return f'{phrase}.gif'
    return None


# --- Speech Recognition and GIF Selection ---
@app.route('/run_assistant')
@login_required
def run_assistant():
    def transcribe_audio():
        recognizer = sr.Recognizer()
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source)
            print("I am Listening")
            audio = recognizer.listen(source)
            try:
                text = recognizer.recognize_google(audio).lower()
                print('You Said:', text)
                return text
            except sr.UnknownValueError:
                print("Google Speech Recognition could not understand audio")
                return ""
            except sr.RequestError as e:
                print(f"Could not request results from Google Speech Recognition service; {e}")
                return ""
    
    text = transcribe_audio()

    if text:
        # 1. Try Keyword Matching first
        gif_filename = find_best_gif_keyword(text) 

        # 2. If no keyword match, try Cosine Similarity
        if not gif_filename:
            best_match_phrase = find_best_gif_cosine(text)
            gif_filename = f'{best_match_phrase}.gif' if best_match_phrase else None

        # 3. If still no match, try KMeans Clustering
        if not gif_filename:
            gif_filename = find_best_gif_clustering(text) 

        if gif_filename: 
            gif_path = os.path.join(app.root_path, 'static', 'ISL_Gifs', gif_filename)

            if os.path.exists(gif_path):
                return jsonify({'gif_path': url_for('static', filename=f'ISL_Gifs/{gif_filename}')})
            else:
                flash(f'GIF for "{gif_filename}" not found in the directory.', 'danger')
    return jsonify({'gif_path': None})


if __name__ == '__main__':
    with app.app_context(): 
        db.create_all()  
    app.run(debug=True) 