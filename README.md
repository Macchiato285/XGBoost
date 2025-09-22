# XGBoost Web App

Ứng dụng web dự đoán bằng mô hình **XGBoost** với Flask.  
Project này bao gồm các bước huấn luyện mô hình, lưu model, và xây dựng giao diện web để nhập dữ liệu và nhận kết quả dự đoán.

---

## 📂 Cấu trúc thư mục

XGboost/
│── app.py # Flask web app
│── XGboost.py # File train model
│── requirements.txt # Danh sách thư viện cần cài
│── README.md # Hướng dẫn (file này)
│
├── templates/
│ └── index.html # Giao diện web (form nhập dữ liệu)
│
├── static/
│ └── style.css # CSS cho giao diện (nếu có)
│
├── output_model/
│ ├── xgb_final_model.joblib # File model đã train
│ └── preprocessor.joblib # Bộ tiền xử lý dữ liệu
│
└── data/
└── cs-training.csv # Dataset gốc (nếu muốn train lại)
## Giao diện
<img width="748" height="631" alt="image" src="https://github.com/user-attachments/assets/45dcbbe1-cf82-4e65-8acf-90a8cc3a6aaa" />
