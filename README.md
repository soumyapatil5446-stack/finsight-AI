# 💰 FinSight AI v2 — Personal Finance Risk Advisor
### Hackathon Round 2 | AI/ML + Full-Stack | Business & Finance

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run
python app.py

# 3. Visit
http://localhost:5000
```
- Register a new account → Login → Upload CSV or enter data → Analyze!

---

## ✅ What's In This Version

| Feature | Tech Used |
|---|---|
| **User Auth** | Flask sessions + Werkzeug password hashing |
| **Database** | SQLite via Flask-SQLAlchemy (3 models) |
| **Anomaly Detection** | Z-Score + IQR dual-method ML |
| **Risk Scoring** | Custom weighted scoring algorithm |
| **Charts** | Chart.js 4 (Donut + Bar charts) |
| **Modern UI** | Glassmorphism, CSS animations, responsive |
| **CSV Upload** | Drag & drop with auto column detection |
| **Analysis History** | Stored in DB, shown in History tab |
| **REST API** | Clean `/api/*` endpoints |

---

## 🗄️ Database Schema

```
User
 ├── id, username, email, password_hash, created_at
 └── → Analysis (one-to-many)

Analysis
 ├── id, user_id, income, total_spend, savings_rate
 ├── overall_score, risk_level, anomaly_count
 ├── categories_json, feedback_json, created_at
 └── → Transaction (one-to-many)

Transaction
 ├── id, user_id, analysis_id
 ├── date, description, category, amount
 └── is_anomaly, zscore, created_at
```

---

## 🧠 ML Logic

### Anomaly Detection (Dual Method)
```python
# Z-Score
z = (x - mean) / std  →  flag if |z| > 2

# IQR
flag if x < Q1 - 1.5*IQR  OR  x > Q3 + 1.5*IQR

# Anomaly = either method flags it
```

### Risk Score Formula
```
Score (0-100) =
  savings_component   (0-40)  → higher savings = better
+ risky_spend_component (0-30) → less risky spend = better
+ anomaly_component   (0-30)  → fewer anomalies = better
- anomaly_penalty     (0-40)  → penalize per anomaly
```

### Risk Levels
| Score | Level |
|---|---|
| 75–100 | 🟢 Low Risk |
| 50–74  | 🟡 Moderate Risk |
| 30–49  | 🟠 High Risk |
| 0–29   | 🔴 Critical Risk |

---

## 📁 Project Structure

```
finsight_v2/
├── app.py                  # Flask app + SQLAlchemy + ML engine
├── requirements.txt
├── finsight.db             # Auto-created SQLite DB on first run
└── templates/
    ├── auth.html           # Login / Register (glassmorphism)
    └── dashboard.html      # Main dashboard (charts, anomaly table, history)
```

---

## 🎯 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/register` | Create new user |
| POST | `/api/login` | Login |
| POST | `/api/logout` | Logout |
| GET  | `/api/me` | Get current user |
| POST | `/api/analyze` | Run analysis + save to DB |
| GET  | `/api/history` | Get past 10 analyses |
| POST | `/api/upload_csv` | Parse CSV file |

---

*FinSight AI v2 — Built for Hackathon Round 2*
