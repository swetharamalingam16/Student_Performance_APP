from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load('student_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        study_hours = float(request.form['study_hours'])
        attendance = float(request.form['attendance'])
        parental_education = int(request.form['parental_education'])
        gender = int(request.form['gender'])
        
        # Prepare input for model
        features = np.array([[study_hours, attendance, parental_education, gender]])
        prediction = model.predict(features)[0]
        
        return render_template('index.html', prediction_text=f"Predicted Exam Score: {round(prediction, 2)} / 100")
    
    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
