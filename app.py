from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model once at startup
with open(r'C:\Users\ayana\OneDrive\Desktop\Ayana_logistic\m l prgrm\logistic regrssion\model.pkl','rb') as file:
    model = pickle.load(file)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    pclass = int(data['Pclass'])
    sex = 0 if data['Sex'].lower() == 'male' else 1
    age = float(data['Age'])
    sibsp = int(data['SibSp'])
    parch = int(data['Parch'])
    fare = float(data['Fare'])
    embarked_map = {'S': 0, 'C': 1, 'Q': 2}
    embarked = embarked_map[data['Embarked'].upper()]

    input_data = np.array([pclass, sex, age, sibsp, parch, fare, embarked]).reshape(1, -1)
    prediction = model.predict(input_data)
    result = 'The person survived' if prediction[0] == 1 else 'The person did not survive'

    return jsonify({'prediction': result})

if __name__ == '__main__':
    app.run(debug=True)