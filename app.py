from flask import Flask, render_template, request
import pandas as pd
import pickle
import os

app = Flask(__name__)

# Load dataset
DF_PATH = 'data/dataset.csv'
try:
    if os.path.exists(DF_PATH):
        df = pd.read_csv(DF_PATH)
    else:
        df = pd.DataFrame()
except Exception:
    df = pd.DataFrame()

# Load model
MODEL_PATH = 'models/model.pkl'
try:
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
    else:
        model = None
except Exception:
    model = None

def get_animal_data(animal_name):
    if df.empty:
        return []
    animal_df = df[df['animal'] == animal_name.lower()]
    # Return unique breeds
    return animal_df.drop_duplicates(subset=['breed']).to_dict(orient='records')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        animal = request.form.get('animal')
        breed = request.form.get('breed')
        age = int(request.form.get('age', 0))
        activity = request.form.get('activity')
        food = request.form.get('food')
        
        if model:
            # Create DataFrame for prediction
            input_df = pd.DataFrame([[animal, breed, age, activity, food]], 
                                    columns=['animal', 'breed', 'age', 'activity', 'food'])
            prediction = model.predict(input_df)[0]
            
            # Simple health status text
            if prediction == 'High':
                health_status = 'Needs Attention'
                suggestions = 'Please consult a vet and consider a better diet and more activity.'
            elif prediction == 'Medium':
                health_status = 'Fair'
                suggestions = 'Monitor health, maintain regular checkups.'
            else:
                health_status = 'Good'
                suggestions = 'Keep up the good work! Healthy lifestyle maintained.'
        else:
            prediction = "Model not found"
            health_status = "Unknown"
            suggestions = "N/A"
            
        return render_template('predict.html', result=True, prediction=prediction, 
                               health_status=health_status, suggestions=suggestions,
                               animal=animal, breed=breed, age=age)
                               
    return render_template('predict.html', result=False)

# Animal Routes
@app.route('/dogs')
def dogs():
    return render_template('dogs.html', animals=get_animal_data('dogs'))

@app.route('/cats')
def cats():
    return render_template('cats.html', animals=get_animal_data('cats'))

@app.route('/squirrel')
def squirrel():
    return render_template('squirrel.html', animals=get_animal_data('squirrel'))

@app.route('/rabbit')
def rabbit():
    return render_template('rabbit.html', animals=get_animal_data('rabbit'))

@app.route('/cow')
def cow():
    return render_template('cow.html', animals=get_animal_data('cow'))

@app.route('/parrot')
def parrot():
    return render_template('parrot.html', animals=get_animal_data('parrot'))

@app.route('/goat')
def goat():
    return render_template('goat.html', animals=get_animal_data('goat'))

@app.route('/hen')
def hen():
    return render_template('hen.html', animals=get_animal_data('hen'))

@app.route('/pigeon')
def pigeon():
    return render_template('pigeon.html', animals=get_animal_data('pigeon'))

@app.route('/fish')
def fish():
    return render_template('fish.html', animals=get_animal_data('fish'))

if __name__ == '__main__':
    app.run(debug=True)
