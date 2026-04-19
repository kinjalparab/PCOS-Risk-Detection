from flask import Flask, render_template, request
import joblib
import os
import pandas as pd

app = Flask(__name__)

model_path = os.path.join("models", "pcos_pipeline.pkl")
model = joblib.load(model_path)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        age = float(request.form["age"])
        weight = float(request.form["weight"])
        height = float(request.form["height"])
        cycle_length = float(request.form["cycle_length"])

        bmi = weight / ((height / 100) ** 2)

        cycle = int(request.form["cycle"])
        weight_gain = int(request.form["weight_gain"])
        hair_growth = int(request.form["hair_growth"])
        skin_darkening = int(request.form["skin_darkening"])
        hair_loss = int(request.form["hair_loss"])
        pimples = int(request.form["pimples"])
        fast_food = int(request.form["fast_food"])
        exercise = int(request.form["exercise"])

        features = pd.DataFrame([{
            "age_yrs": age,
            "bmi": bmi,
            "cycle_length_days": cycle_length,
            "cycle_r_i": cycle,
            "weight_gain_y_n": weight_gain,
            "hair_growth_y_n": hair_growth,
            "skin_darkening_y_n": skin_darkening,
            "hair_loss_y_n": hair_loss,
            "pimples_y_n": pimples,
            "fast_food_y_n": fast_food,
            "reg_exercise_y_n": exercise
        }])

        prob = model.predict_proba(features)[0][1]

        if prob < 0.30:
            result = "Low Risk"
        elif prob < 0.70:
            result = "Moderate Risk"
        else:
            result = "High Risk"

        suggestions = [
            "Maintain a balanced diet and reduce junk food intake.",
            "Exercise regularly and stay physically active.",
            "Track your menstrual cycle and symptoms regularly.",
            "Maintain proper sleep and reduce stress."
        ]

        if result == "High Risk":
            doctor = "Strongly recommended to consult a gynecologist or endocrinologist."
        elif result == "Moderate Risk":
            doctor = "Consider consulting a doctor if symptoms continue or worsen."
        else:
            doctor = "Currently low risk, but continue maintaining a healthy lifestyle."

        return render_template(
            "index.html",
            result=result,
            probability=round(prob * 100, 2),
            suggestions=suggestions,
            doctor=doctor
        )

    except Exception as e:
        return f"Error: {str(e)}"


if __name__ == "__main__":
    app.run(debug=True)