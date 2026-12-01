from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3
import os
import json
import pandas as pd
import numpy as np
from data_processor import DataProcessor
from ml_models import train_all_models, MLClassifiers, ProbabilisticEnsembleDL
import plotly
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SESSION_SECRET', 'your-secret-key-here-change-in-production')

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# Initialize data processor
data_processor = DataProcessor()

# Database setup
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  name TEXT NOT NULL,
                  mobile TEXT NOT NULL,
                  email TEXT UNIQUE NOT NULL,
                  address TEXT NOT NULL,
                  password TEXT NOT NULL)''')
    conn.commit()
    conn.close()

class User(UserMixin):
    def __init__(self, id, name, email):
        self.id = id
        self.name = name
        self.email = email

@login_manager.user_loader
def load_user(user_id):
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('SELECT id, name, email FROM users WHERE id = ?', (user_id,))
    user_data = c.fetchone()
    conn.close()
    if user_data:
        return User(user_data[0], user_data[1], user_data[2])
    return None

@app.route('/')
def index():
    return redirect(url_for('home'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form.get('name')
        mobile = request.form.get('mobile')
        email = request.form.get('email')
        address = request.form.get('address')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        if password != confirm_password:
            flash('Passwords do not match!', 'error')
            return render_template('register.html')
        
        hashed_password = generate_password_hash(password)
        
        try:
            conn = sqlite3.connect('users.db')
            c = conn.cursor()
            c.execute('INSERT INTO users (name, mobile, email, address, password) VALUES (?, ?, ?, ?, ?)',
                     (name, mobile, email, address, hashed_password))
            conn.commit()
            conn.close()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Email already exists!', 'error')
            return render_template('register.html')
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute('SELECT id, name, email, password FROM users WHERE email = ?', (email,))
        user_data = c.fetchone()
        conn.close()
        
        if user_data and check_password_hash(user_data[3], password):
            user = User(user_data[0], user_data[1], user_data[2])
            login_user(user)
            return redirect(url_for('home'))
        else:
            flash('Invalid email or password!', 'error')
    
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('home'))

@app.route('/home')

def home():
    return render_template('home.html', user=current_user)

@app.route('/prediction', methods=['GET', 'POST'])
@login_required
def prediction():
    if request.method == 'POST':
        # Get input values
        input_data = {
            'Genetics': request.form.get('genetics'),
            'Medical Conditions': request.form.get('medical_conditions'),
            'Nutritional Deficiencies ': request.form.get('nutritional_deficiencies'),
            'Stress': request.form.get('stress'),
            'Age': int(request.form.get('age', 0)),
            'Poor Hair Care Habits ': request.form.get('poor_hair_care'),
            'Environmental Factors': request.form.get('environmental_factors'),
            'Smoking': request.form.get('smoking'),
            'Weight Loss ': request.form.get('weight_loss')
        }
        
        # Load encoders
        data_processor.load_encoders()
        
        # Encode input
        encoded_input = data_processor.encode_input(input_data)
        X_input = pd.DataFrame([encoded_input])
        
        predictions = {}
        target_columns = ['Hair Loss', 'Medications & Treatments', 'Hormonal Changes']
        
        for target in target_columns:
            # Try to load a model for this target
            model_path = f'models/{target}_Probabilistic_Ensemble_DL.pkl'
            if os.path.exists(model_path):
                model = joblib.load(model_path)
                pred = model.predict(X_input)[0]
                predictions[target] = data_processor.decode_output(target, pred)
            else:
                predictions[target] = 'Model not trained'
        
        return render_template('prediction.html', predictions=predictions, show_results=True)
    
    # Load feature options for dropdown
    data_processor.load_encoders()
    if data_processor.encoders:
        feature_options = data_processor.get_feature_options()
    else:
        # Load data to get options
        df = data_processor.load_data()
        df = data_processor.preprocess_data(df)
        data_processor.save_encoders()
        feature_options = data_processor.get_feature_options()
    
    return render_template('prediction.html', feature_options=feature_options, show_results=False)

@app.route('/eda')
@login_required
def eda():
    df = data_processor.load_data()
    
    # Basic statistics
    stats = df.describe().to_html(classes='table table-striped')
    
    # Create visualizations
    graphs = []
    
    # 1. Hair Loss Distribution
    fig1 = px.pie(df, names='Hair Loss', title='Hair Loss Distribution')
    graphs.append(plotly.io.to_html(fig1, full_html=False))
    
    # 2. Age Distribution
    fig2 = px.histogram(df, x='Age', title='Age Distribution', nbins=20)
    graphs.append(plotly.io.to_html(fig2, full_html=False))
    
    # 3. Stress vs Hair Loss
    stress_counts = df.groupby(['Stress', 'Hair Loss']).size().reset_index(name='count')
    fig3 = px.bar(stress_counts, x='Stress', y='count', color='Hair Loss', 
                  title='Stress Levels vs Hair Loss', barmode='group')
    graphs.append(plotly.io.to_html(fig3, full_html=False))
    
    # 4. Genetics vs Hair Loss
    genetics_counts = df.groupby(['Genetics', 'Hair Loss']).size().reset_index(name='count')
    fig4 = px.bar(genetics_counts, x='Genetics', y='count', color='Hair Loss',
                  title='Genetics vs Hair Loss', barmode='group')
    graphs.append(plotly.io.to_html(fig4, full_html=False))
    
    # 5. Correlation heatmap (for numeric columns)
    numeric_df = df.copy()
    for col in numeric_df.columns:
        if numeric_df[col].dtype == 'object':
            numeric_df[col] = pd.Categorical(numeric_df[col]).codes
    
    corr_matrix = numeric_df.corr()
    fig5 = px.imshow(corr_matrix, title='Feature Correlation Heatmap',
                     labels=dict(color="Correlation"), aspect="auto")
    graphs.append(plotly.io.to_html(fig5, full_html=False))
    
    return render_template('eda.html', stats=stats, graphs=graphs)

@app.route('/train_models', methods=['POST'])
@login_required
def train_models():
    target = request.json.get('target')
    
    try:
        results = train_all_models(data_processor, target)
        return jsonify({'status': 'success', 'message': f'Models for {target} trained successfully!'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/hair_loss_analysis')
@login_required
def hair_loss_analysis():
    return classifier_analysis('Hair Loss')

@app.route('/medications_analysis')
@login_required
def medications_analysis():
    return classifier_analysis('Medications & Treatments')

@app.route('/hormonal_analysis')
@login_required
def hormonal_analysis():
    return classifier_analysis('Hormonal Changes')

def classifier_analysis(target_column):
    # Check if models exist
    results_path = f'models/{target_column}_results.json'
    
    if not os.path.exists(results_path):
        return render_template('classifier_analysis.html', 
                             target=target_column, 
                             trained=False,
                             message='Models not trained yet. Please train models first.')
    
    # Load results
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    # Prepare data for visualization
    model_names = list(results.keys())
    accuracies = [results[m]['accuracy'] for m in model_names]
    precisions = [results[m]['precision'] for m in model_names]
    recalls = [results[m]['recall'] for m in model_names]
    f1_scores = [results[m]['f1_score'] for m in model_names]
    
    # Create comparison chart
    fig = go.Figure()
    fig.add_trace(go.Bar(name='Accuracy', x=model_names, y=accuracies))
    fig.add_trace(go.Bar(name='Precision', x=model_names, y=precisions))
    fig.add_trace(go.Bar(name='Recall', x=model_names, y=recalls))
    fig.add_trace(go.Bar(name='F1-Score', x=model_names, y=f1_scores))
    
    fig.update_layout(barmode='group', title=f'{target_column} - Model Performance Comparison',
                     xaxis_title='Models', yaxis_title='Score')
    comparison_chart = plotly.io.to_html(fig, full_html=False)
    
    return render_template('classifier_analysis.html',
                         target=target_column,
                         trained=True,
                         results=results,
                         comparison_chart=comparison_chart)

@app.route('/performance_comparison')
@login_required
def performance_comparison():
    targets = ['Hair Loss', 'Medications & Treatments', 'Hormonal Changes']
    all_results = {}
    
    for target in targets:
        results_path = f'models/{target}_results.json'
        if os.path.exists(results_path):
            with open(results_path, 'r') as f:
                all_results[target] = json.load(f)
    
    if not all_results:
        return render_template('performance_comparison.html',
                             trained=False,
                             message='No models trained yet. Please train models first.')
    
    # Create comprehensive comparison
    model_names = []
    if all_results:
        model_names = list(list(all_results.values())[0].keys())
    
    # Create subplots for each metric
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    charts = []
    
    for metric in metrics:
        fig = go.Figure()
        for target in all_results.keys():
            values = [all_results[target][m][metric] for m in model_names]
            fig.add_trace(go.Bar(name=target, x=model_names, y=values))
        
        fig.update_layout(barmode='group', title=f'{metric.replace("_", " ").title()} Comparison Across All Targets',
                         xaxis_title='Models', yaxis_title=metric.replace('_', ' ').title())
        charts.append(plotly.io.to_html(fig, full_html=False))
    
    return render_template('performance_comparison.html',
                         trained=True,
                         all_results=all_results,
                         charts=charts,
                         model_names=model_names)

if __name__ == '__main__':
    init_db()
    app.run(host='0.0.0.0', port=5000, debug=True)
