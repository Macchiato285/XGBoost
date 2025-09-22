from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load model & preprocessor đã được lưu từ XGboost.py
MODEL_PATH = os.path.join("output_model", "xgb_final_model.joblib")
PREPROCESSOR_PATH = os.path.join("output_model", "preprocessor.joblib")

model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Lấy dữ liệu từ form 
        f1 = float(request.form["f1"])
        f2 = float(request.form["f2"])
        f3 = float(request.form["f3"])
        f4 = float(request.form["f4"])
        f5 = float(request.form["f5"])
        f6 = float(request.form["f6"])
        f7 = float(request.form["f7"])
        f8 = float(request.form["f8"])
        f9 = float(request.form["f9"])
        f10 = float(request.form["f10"])

        # Gom dữ liệu thành mảng numpy
        X_input = np.array([[f1, f2, f3, f4, f5, f6, f7, f8, f9, f10 ]])

        # Tiền xử lý
        X_processed = preprocessor.transform(X_input)

        # Dự đoán
        y_pred = model.predict(X_processed)[0]
        y_prob = model.predict_proba(X_processed)[0][1]

        return render_template(
            "index.html",
            prediction_text=f"Kết quả dự đoán: {y_pred} (Xác suất = {y_prob:.2f})"
        )
    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Lỗi khi dự đoán: {str(e)}"
        )

if __name__ == "__main__":
    app.run(debug=True)
