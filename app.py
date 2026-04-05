from flask import Flask, request, jsonify, render_template, session, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import pandas as pd
import numpy as np
from io import StringIO
import json
from datetime import datetime
import os

app = Flask(__name__)
app.secret_key = "finsight_hackathon_2025_secret"
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///finsight.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

db = SQLAlchemy(app)

# ═══════════════════════════════════════════════════════
# DATABASE MODELS
# ═══════════════════════════════════════════════════════

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    analyses = db.relationship("Analysis", backref="user", lazy=True, cascade="all, delete-orphan")

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)


class Analysis(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    income = db.Column(db.Float, nullable=False)
    total_spend = db.Column(db.Float, nullable=False)
    savings_rate = db.Column(db.Float, nullable=False)
    overall_score = db.Column(db.Integer, nullable=False)
    risk_level = db.Column(db.String(50), nullable=False)
    anomaly_count = db.Column(db.Integer, default=0)
    categories_json = db.Column(db.Text)   # JSON string
    feedback_json = db.Column(db.Text)     # JSON string


class Transaction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    analysis_id = db.Column(db.Integer, db.ForeignKey("analysis.id"), nullable=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    date = db.Column(db.String(30))
    description = db.Column(db.String(200))
    category = db.Column(db.String(80))
    amount = db.Column(db.Float, nullable=False)
    is_anomaly = db.Column(db.Boolean, default=False)
    zscore = db.Column(db.Float, default=0.0)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


# ═══════════════════════════════════════════════════════
# ML / ANALYSIS ENGINE
# ═══════════════════════════════════════════════════════

def detect_anomalies(amounts):
    amounts = np.array(amounts, dtype=float)
    if len(amounts) < 2:
        return [False] * len(amounts), [0.0] * len(amounts)
    mean, std = amounts.mean(), amounts.std()
    z_scores = (amounts - mean) / (std + 1e-9)
    Q1, Q3 = np.percentile(amounts, 25), np.percentile(amounts, 75)
    IQR = Q3 - Q1
    iqr_flags = (amounts < Q1 - 1.5 * IQR) | (amounts > Q3 + 1.5 * IQR)
    anomaly_flags = (np.abs(z_scores) > 2) | iqr_flags
    return anomaly_flags.tolist(), z_scores.tolist()


def analyze_finance(data):
    risky_cats = {"gambling", "luxury", "alcohol", "subscriptions", "entertainment", "betting", "casino"}
    essential_cats = {"rent", "groceries", "utilities", "insurance", "medical", "health", "education"}

    categories = data.get("categories", {})
    income = float(data.get("income", 1))
    transactions = data.get("transactions", [])

    cat_risk = {}
    for cat, amt in categories.items():
        ratio = amt / income
        is_risky = cat.lower() in risky_cats
        score = min(100, int(ratio * 200 if is_risky else ratio * 100))
        cat_risk[cat] = {
            "amount": float(amt),
            "ratio": round(ratio * 100, 1),
            "score": score,
            "risky": is_risky,
            "essential": cat.lower() in essential_cats
        }

    anomaly_results = []
    if transactions:
        amounts = [t["amount"] for t in transactions]
        flags, zscores = detect_anomalies(amounts)
        for i, t in enumerate(transactions):
            anomaly_results.append({
                "date": t.get("date", ""),
                "description": t.get("description", "Transaction"),
                "category": t.get("category", "General"),
                "amount": float(t["amount"]),
                "anomaly": bool(flags[i]),
                "zscore": round(float(zscores[i]), 2)
            })

    total_spend = sum(categories.values())
    savings_rate = max(0, (income - total_spend) / income)
    anomaly_count = sum(1 for a in anomaly_results if a["anomaly"])

    risky_spend = sum(v["amount"] for v in cat_risk.values() if v["risky"])
    risky_ratio = risky_spend / income

    overall_score = max(0, min(100,
        int(savings_rate * 40) +
        int(max(0, 1 - risky_ratio * 3) * 30) +
        int(max(0, 1 - anomaly_count / 5) * 30) -
        min(40, anomaly_count * 8)
    ))

    feedback = []
    if savings_rate < 0.1:
        feedback.append({"type": "danger", "icon": "🚨", "msg": f"Critical: Saving only {savings_rate*100:.1f}% of income. Target ≥ 20%."})
    elif savings_rate < 0.2:
        feedback.append({"type": "warning", "icon": "⚠️", "msg": f"Low savings rate ({savings_rate*100:.1f}%). Reduce discretionary spend."})
    else:
        feedback.append({"type": "success", "icon": "✅", "msg": f"Healthy savings rate of {savings_rate*100:.1f}%. Keep going!"})

    if risky_ratio > 0.3:
        feedback.append({"type": "danger", "icon": "🎰", "msg": f"Risky spending is {risky_ratio*100:.1f}% of income — dangerously high!"})
    elif risky_ratio > 0.15:
        feedback.append({"type": "warning", "icon": "⚠️", "msg": f"Discretionary/risky spending at {risky_ratio*100:.1f}% of income."})

    if anomaly_count > 0:
        feedback.append({"type": "warning", "icon": "🔍", "msg": f"{anomaly_count} anomalous transaction(s) detected. Review immediately."})

    for cat, info in cat_risk.items():
        if info["ratio"] > 40 and not info["essential"]:
            feedback.append({"type": "warning", "icon": "💸", "msg": f"'{cat}' consuming {info['ratio']}% of income — consider cutting."})

    if overall_score >= 75:
        risk_level = "Low Risk"
    elif overall_score >= 50:
        risk_level = "Moderate Risk"
    elif overall_score >= 30:
        risk_level = "High Risk"
    else:
        risk_level = "Critical Risk"

    return {
        "overall_score": overall_score,
        "risk_level": risk_level,
        "savings_rate": round(savings_rate * 100, 1),
        "total_spend": round(float(total_spend), 2),
        "income": income,
        "cat_risk": cat_risk,
        "anomalies": anomaly_results,
        "feedback": feedback,
        "anomaly_count": anomaly_count
    }


# ═══════════════════════════════════════════════════════
# AUTH ROUTES
# ═══════════════════════════════════════════════════════

@app.route("/")
def index():
    if "user_id" not in session:
        return redirect(url_for("login_page"))
    return render_template("dashboard.html")

@app.route("/login")
def login_page():
    return render_template("auth.html")

@app.route("/api/register", methods=["POST"])
def register():
    data = request.get_json()
    if User.query.filter_by(username=data["username"]).first():
        return jsonify({"status": "error", "message": "Username already exists"}), 400
    if User.query.filter_by(email=data["email"]).first():
        return jsonify({"status": "error", "message": "Email already registered"}), 400
    user = User(username=data["username"], email=data["email"])
    user.set_password(data["password"])
    db.session.add(user)
    db.session.commit()
    session["user_id"] = user.id
    session["username"] = user.username
    return jsonify({"status": "ok", "username": user.username})

@app.route("/api/login", methods=["POST"])
def login():
    data = request.get_json()
    user = User.query.filter_by(username=data["username"]).first()
    if not user or not user.check_password(data["password"]):
        return jsonify({"status": "error", "message": "Invalid credentials"}), 401
    session["user_id"] = user.id
    session["username"] = user.username
    return jsonify({"status": "ok", "username": user.username})

@app.route("/api/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"status": "ok"})


# ═══════════════════════════════════════════════════════
# ANALYSIS ROUTES
# ═══════════════════════════════════════════════════════

@app.route("/api/analyze", methods=["POST"])
def analyze():
    if "user_id" not in session:
        return jsonify({"status": "error", "message": "Not authenticated"}), 401
    try:
        payload = request.get_json()
        result = analyze_finance(payload)

        # Save to DB
        analysis = Analysis(
            user_id=session["user_id"],
            income=result["income"],
            total_spend=result["total_spend"],
            savings_rate=result["savings_rate"],
            overall_score=result["overall_score"],
            risk_level=result["risk_level"],
            anomaly_count=result["anomaly_count"],
            categories_json=json.dumps(result["cat_risk"]),
            feedback_json=json.dumps(result["feedback"])
        )
        db.session.add(analysis)
        db.session.flush()

        for a in result["anomalies"]:
            txn = Transaction(
                analysis_id=analysis.id,
                user_id=session["user_id"],
                date=a["date"],
                description=a["description"],
                category=a.get("category", "General"),
                amount=a["amount"],
                is_anomaly=a["anomaly"],
                zscore=a["zscore"]
            )
            db.session.add(txn)

        db.session.commit()
        result["analysis_id"] = analysis.id
        return jsonify({"status": "ok", "result": result})
    except Exception as e:
        db.session.rollback()
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route("/api/history", methods=["GET"])
def history():
    if "user_id" not in session:
        return jsonify({"status": "error", "message": "Not authenticated"}), 401
    analyses = Analysis.query.filter_by(user_id=session["user_id"])\
        .order_by(Analysis.created_at.desc()).limit(10).all()
    data = []
    for a in analyses:
        data.append({
            "id": a.id,
            "date": a.created_at.strftime("%b %d, %Y %H:%M"),
            "income": a.income,
            "total_spend": a.total_spend,
            "savings_rate": a.savings_rate,
            "overall_score": a.overall_score,
            "risk_level": a.risk_level,
            "anomaly_count": a.anomaly_count
        })
    return jsonify({"status": "ok", "history": data})


@app.route("/api/upload_csv", methods=["POST"])
def upload_csv():
    if "user_id" not in session:
        return jsonify({"status": "error", "message": "Not authenticated"}), 401
    try:
        file = request.files.get("file")
        if not file:
            return jsonify({"status": "error", "message": "No file uploaded"}), 400
        content = file.read().decode("utf-8")
        df = pd.read_csv(StringIO(content))
        df.columns = [c.strip().lower() for c in df.columns]

        amount_col = next((c for c in df.columns if any(k in c for k in ["amount","amt","spend","price"])), None)
        cat_col = next((c for c in df.columns if any(k in c for k in ["category","cat","type"])), None)
        date_col = next((c for c in df.columns if any(k in c for k in ["date","time","day"])), None)
        desc_col = next((c for c in df.columns if any(k in c for k in ["desc","note","merchant","name","narration"])), None)

        if not amount_col:
            return jsonify({"status": "error", "message": "CSV must have an 'amount' column"}), 400

        df[amount_col] = pd.to_numeric(df[amount_col], errors="coerce").fillna(0).abs()

        categories = {}
        if cat_col:
            categories = {str(k): float(v) for k, v in df.groupby(cat_col)[amount_col].sum().items()}
        else:
            categories = {"General": float(df[amount_col].sum())}

        transactions = []
        for _, row in df.iterrows():
            transactions.append({
                "amount": float(row[amount_col]),
                "date": str(row[date_col]) if date_col else "",
                "description": str(row[desc_col]) if desc_col else "Transaction",
                "category": str(row[cat_col]) if cat_col else "General"
            })

        return jsonify({"status": "ok", "categories": categories, "transactions": transactions})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route("/api/me", methods=["GET"])
def me():
    if "user_id" not in session:
        return jsonify({"status": "error"}), 401
    return jsonify({"status": "ok", "username": session.get("username")})


if __name__ == "__main__":
    with app.app_context():
        db.create_all()
        print("✅ Database initialized: finsight.db")
    app.run(debug=True, port=5000)
