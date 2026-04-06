import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import io
import tempfile
import sqlite3
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="Bank Campaign App", page_icon="🏦", layout="wide")

# ---------------- LOAD MODEL ----------------
model = joblib.load("model.pkl")
encoders = joblib.load("encoders.pkl")
# load expected feature columns (saved after training)
try:
    feature_columns = joblib.load("columns.pkl")
except Exception:
    feature_columns = None

# ---------------- LOGIN SYSTEM ----------------
def login():
    st.markdown("<h1 style='text-align:center;'>🔐 Login</h1>", unsafe_allow_html=True)

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == "admin" and password == "1234":
            st.session_state["login"] = True
        else:
            st.error("❌ Invalid Username or Password")

if "login" not in st.session_state:
    st.session_state["login"] = False

if not st.session_state["login"]:
    login()
    st.stop()

# ---------------- PREMIUM DARK UI ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(to right, #141e30, #243b55);
    color: white;
}
section[data-testid="stSidebar"] {
    background-color: #1c1f26;
}
.stButton>button {
    background-color: #00c6ff;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 16px;
}
.card {
    background-color: #1e222a;
    padding: 20px;
    border-radius: 15px;
    margin-top: 10px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- TITLE ----------------
st.markdown("<h1 style='text-align:center; color:#00c6ff;'>🏦 Bank Campaign Prediction System</h1>", unsafe_allow_html=True)

# ---------------- DASHBOARD METRICS ----------------
col1, col2, col3 = st.columns(3)
col1.metric("Total Campaigns", "4521")
col2.metric("Success Rate", "68%")
col3.metric("Model Accuracy", "91%")

# ---------------- SIDEBAR INPUT ----------------
st.sidebar.header("📥 Customer Input")

age = st.sidebar.slider("Age", 18, 100, 25)
balance = st.sidebar.number_input("Balance", value=1000)
duration = st.sidebar.number_input("Call Duration", value=100)
campaign = st.sidebar.number_input("Campaign Contacts", value=1)

job = st.sidebar.selectbox("Job", ["admin.", "technician", "services", "management"])
marital = st.sidebar.selectbox("Marital Status", ["single", "married", "divorced"])
education = st.sidebar.selectbox("Education", ["primary", "secondary", "tertiary"])

# ---------------- DATAFRAME ----------------
input_df = pd.DataFrame({
    "age": [age],
    "balance": [balance],
    "duration": [duration],
    "campaign": [campaign],
    "job": [job],
    "marital": [marital],
    "education": [education]
})

# Encoding
for col in ["job", "marital", "education"]:
    input_df[col] = encoders[col].transform(input_df[col])

# ---------------- SINGLE PREDICTION ----------------
st.subheader("🔍 Single Prediction")

if st.button("Predict"):

    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0]

    # Result Card
    if pred == 1:
        st.markdown(f"""
        <div class="card">
        <h2 style="color:#00ff9f;">✅ Customer WILL Subscribe</h2>
        <p>Confidence: {prob[1]:.2f}</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="card">
        <h2 style="color:#ff4b4b;">❌ Customer will NOT Subscribe</h2>
        <p>Confidence: {prob[0]:.2f}</p>
        </div>
        """, unsafe_allow_html=True)

    # ---------------- GRAPH ----------------
    st.subheader("📊 Prediction Probability")

    fig, ax = plt.subplots()
    ax.bar(["No", "Yes"], prob)
    ax.set_ylabel("Probability")
    st.pyplot(fig)

# ---------------- BULK UPLOAD (CSV/JSON/Excel/SQLite/.sql) ----------------
st.markdown("---")
st.subheader("📂 Bulk Prediction (Upload CSV / JSON / Excel / SQLite / SQL script)")

file = st.file_uploader("Upload file", type=['csv', 'json', 'xls', 'xlsx', 'db', 'sqlite', 'sql'])

if file is not None:
    filename = file.name
    ext = filename.split('.')[-1].lower()

    data = None
    tmp_db_path = None

    try:
        if ext == 'csv':
            data = pd.read_csv(file)
        elif ext in ('xls', 'xlsx'):
            data = pd.read_excel(file)
        elif ext == 'json':
            try:
                data = pd.read_json(file)
            except ValueError:
                # try line-delimited json
                data = pd.read_json(file, lines=True)
        elif ext in ('db', 'sqlite'):
            # write uploaded bytes to a temp file and read first table
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.' + ext)
            tmp.write(file.getvalue())
            tmp.close()
            tmp_db_path = tmp.name
            conn = sqlite3.connect(tmp_db_path)
            try:
                tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table'", conn)
                if tables.empty:
                    raise ValueError('No tables found in uploaded SQLite database')
                first_table = tables['name'].iloc[0]
                data = pd.read_sql_query(f"SELECT * FROM '{first_table}'", conn)
            finally:
                conn.close()
        elif ext == 'sql':
            # treat uploaded SQL as script: create temp sqlite DB, execute script, read first table
            sql_text = file.getvalue().decode('utf-8', errors='ignore')
            tmp_db = tempfile.NamedTemporaryFile(delete=False, suffix='.db')
            tmp_db.close()
            tmp_db_path = tmp_db.name
            conn = sqlite3.connect(tmp_db_path)
            try:
                conn.executescript(sql_text)
                tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table'", conn)
                if tables.empty:
                    raise ValueError('No tables created by SQL script')
                first_table = tables['name'].iloc[0]
                data = pd.read_sql_query(f"SELECT * FROM '{first_table}'", conn)
            finally:
                conn.close()
        else:
            st.error("Unsupported file type")
    except Exception as e:
        st.error(f"⚠️ Could not read uploaded file: {e}")
    finally:
        # remove any temporary DB file
        if tmp_db_path and os.path.exists(tmp_db_path):
            try:
                os.remove(tmp_db_path)
            except Exception:
                pass

    if data is not None:
        # Define required columns: numeric inputs + categorical encoders
        numeric_cols = ["age", "balance", "duration", "campaign"]
        cat_cols = list(encoders.keys())
        required_cols = numeric_cols + cat_cols

        missing = [c for c in required_cols if c not in data.columns]
        if missing:
            st.error(f"⚠️ Missing required columns: {', '.join(missing)}")
        else:
            # Validate numeric columns
            num_problems = []
            for c in numeric_cols:
                coerced = pd.to_numeric(data[c], errors='coerce')
                if coerced.isna().any():
                    num_problems.append(c)
                else:
                    data[c] = coerced

            if num_problems:
                st.error(f"⚠️ Numeric conversion failed for columns: {', '.join(num_problems)}")
            else:
                # Validate categorical values against encoder classes
                invalid_values = {}
                for c in cat_cols:
                    try:
                        classes = set(getattr(encoders[c], 'classes_', []))
                    except Exception:
                        classes = set()
                    values = set(data[c].astype(str).unique())
                    unknown = values - classes if classes else set()
                    if unknown:
                        invalid_values[c] = list(unknown)[:10]

                if invalid_values:
                    msgs = []
                    for k, vals in invalid_values.items():
                        msgs.append(f"{k}: {', '.join(map(str, vals))}")
                    st.error("⚠️ Unknown categorical values found - check these columns: " + "; ".join(msgs))
                else:
                    try:
                        # Encode categorical columns
                        for col in cat_cols:
                            data[col] = encoders[col].transform(data[col])

                        # Align features to those expected by the model
                        if feature_columns is not None:
                            X = data.reindex(columns=feature_columns).fillna(0)
                        else:
                            # fallback: use required_cols order
                            X = data[required_cols]

                        predictions = model.predict(X)
                        data["Prediction"] = predictions

                        st.write(data)

                        results_df = data.copy()

                        # CSV download
                        csv = results_df.to_csv(index=False).encode('utf-8')
                        st.download_button("⬇ Download CSV", csv, "results.csv", "text/csv")

                        # Excel download (graceful if openpyxl missing)
                        try:
                            towrite = io.BytesIO()
                            with pd.ExcelWriter(towrite, engine='openpyxl') as writer:
                                results_df.to_excel(writer, index=False, sheet_name='results')
                            towrite.seek(0)
                            st.download_button("⬇ Download Excel", towrite.getvalue(), "results.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
                        except Exception:
                            st.warning("Excel download unavailable — install openpyxl: `pip install openpyxl`")

                        # JSON download
                        json_str = results_df.to_json(orient='records', indent=2)
                        st.download_button("⬇ Download JSON", json_str, "results.json", "application/json")

                        # SQL download (CREATE + INSERT statements)
                        def df_to_sql(df, table_name='results'):
                            cols = df.columns.tolist()
                            create_stmt = f"CREATE TABLE IF NOT EXISTS {table_name} (" + ", ".join([f"{c} TEXT" for c in cols]) + ");\n"
                            inserts = []
                            for _, row in df.iterrows():
                                vals = []
                                for v in row:
                                    if pd.isna(v):
                                        vals.append("NULL")
                                    else:
                                        s = str(v).replace("'", "''")
                                        vals.append(f"'{s}'")
                                inserts.append(f"INSERT INTO {table_name} ({', '.join(cols)}) VALUES ({', '.join(vals)});")
                            return create_stmt + "\n".join(inserts)

                        sql_str = df_to_sql(results_df)
                        st.download_button("⬇ Download SQL", sql_str, "results.sql", "application/sql")

                    except Exception as e:
                        st.error(f"⚠️ Error running prediction: {e}")

# ---------------- SAMPLE DATA ----------------
st.markdown("---")
st.subheader("📄 Sample Data")

if st.checkbox("Show sample data"):
    try:
        rows = st.slider("Rows to show", 1, 50, 10)
        sample = pd.read_csv("bank.csv")
        df = sample.head(rows)
        st.write(df)

        # CSV download
        csv_bytes = df.to_csv(index=False).encode('utf-8')
        st.download_button("⬇ Download CSV", csv_bytes, "sample.csv", "text/csv")

        # Excel download (graceful if openpyxl missing)
        try:
            towrite = io.BytesIO()
            with pd.ExcelWriter(towrite, engine='openpyxl') as writer:
                df.to_excel(writer, index=False, sheet_name='data')
            towrite.seek(0)
            st.download_button("⬇ Download Excel", towrite.getvalue(), "sample.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        except Exception:
            st.warning("Excel download unavailable — install openpyxl: `pip install openpyxl`")

        # JSON download
        json_str = df.to_json(orient='records', indent=2)
        st.download_button("⬇ Download JSON", json_str, "sample.json", "application/json")

        # SQL download (CREATE + INSERT statements)
        def df_to_sql(df, table_name='bank'):
            cols = df.columns.tolist()
            create_stmt = f"CREATE TABLE IF NOT EXISTS {table_name} (" + ", ".join([f"{c} TEXT" for c in cols]) + ");\n"
            inserts = []
            for _, row in df.iterrows():
                vals = []
                for v in row:
                    if pd.isna(v):
                        vals.append("NULL")
                    else:
                        s = str(v).replace("'", "''")
                        vals.append(f"'{s}'")
                inserts.append(f"INSERT INTO {table_name} ({', '.join(cols)}) VALUES ({', '.join(vals)});")
            return create_stmt + "\n".join(inserts)

        sql_str = df_to_sql(df)
        st.download_button("⬇ Download SQL", sql_str, "sample.sql", "application/sql")

    except Exception as e:
        st.error(f"Could not load sample data: {e}")
