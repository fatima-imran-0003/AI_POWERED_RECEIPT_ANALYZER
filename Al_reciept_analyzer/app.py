import os, certifi
os.environ["SSL_CERT_FILE"] = certifi.where()

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import easyocr
import re
from transformers import pipeline

st.set_page_config(page_title="Receipt Analyzer", layout="centered")

st.title("🧾 Receipt OCR → Table → Spending Analysis → AI Advice")
st.write("Upload a receipt image. App will extract items, categorize spending, and generate advice.")

# -----------------------------
# Caching (fast app)
# -----------------------------
@st.cache_resource
def load_ocr():
    return easyocr.Reader(['en'])

@st.cache_resource
def load_llm():
    # GPT-2 local (no key/token needed)
    return pipeline("text-generation", model="gpt2")

reader = load_ocr()
llm = load_llm()

# -----------------------------
# Preprocess
# -----------------------------
def preprocess(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blur)
    th = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31, 10
    )
    return th

def bbox_center(bbox):
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return (sum(xs)/4.0, sum(ys)/4.0)

def group_into_rows(df, y_tol=14):
    df = df.sort_values(["cy", "cx"]).reset_index(drop=True)
    rows, current = [], []
    last_y = None
    for _, r in df.iterrows():
        if last_y is None or abs(r["cy"] - last_y) <= y_tol:
            current.append(r)
            last_y = r["cy"] if last_y is None else (last_y*0.7 + r["cy"]*0.3)
        else:
            rows.append(pd.DataFrame(current))
            current = [r]
            last_y = r["cy"]
    if current:
        rows.append(pd.DataFrame(current))
    return rows

def assign_category(name):
    n = str(name).lower()
    if any(k in n for k in ["milk","cheese","yogurt","butter","cream"]): return "Dairy"
    if any(k in n for k in ["bread","bun","cake","pastry","pita"]): return "Bakery"
    if any(k in n for k in ["chicken","meat","beef","mutton","fish","wings"]): return "Meat"
    if any(k in n for k in ["chips","cookie","biscuit","chocolate","coke","pepsi","snack"]): return "Snacks"
    if any(k in n for k in ["coffee","tea","water","juice","soda"]): return "Beverages"
    if any(k in n for k in ["soap","toothpaste","razor","shampoo"]): return "Toiletries"
    if any(k in n for k in ["oil","olive","peanut"]): return "Grocery"
    return "Other"

def extract_row_fields(row):
    merged = " ".join([
        str(row.get("Item","")),
        str(row.get("Rate","")),
        str(row.get("Quantity","")),
        str(row.get("Subtotal",""))
    ]).replace("$"," ").strip()

    # common OCR fixes
    merged = merged.replace("O","0").replace("l","1")

    nums = re.findall(r"\d+(?:\.\d+)?", merged)

    item_name = re.sub(r"\d+(?:\.\d+)?", " ", merged)
    item_name = re.sub(r"\s+", " ", item_name).strip()

    rate = qty = subtotal = np.nan
    if len(nums) >= 3:
        rate = float(nums[-3])
        qty = float(nums[-2])
        subtotal = float(nums[-1])
    elif len(nums) == 2:
        rate = float(nums[-2])
        subtotal = float(nums[-1])
    elif len(nums) == 1:
        subtotal = float(nums[-1])

    return pd.Series([item_name, rate, qty, subtotal],
                     index=["Item_clean","Rate_num","Qty_num","Subtotal_num"])

def run_pipeline(img_rgb):
    clean = preprocess(img_rgb)

    # OCR
    results = reader.readtext(clean)

    # Tokens
    tokens = []
    for bbox, text, conf in results:
        if conf < 0.35:
            continue
        cx, cy = bbox_center(bbox)
        tokens.append({"text": text.strip(), "cx": cx, "cy": cy})

    df_tokens = pd.DataFrame(tokens)
    if df_tokens.empty:
        return clean, None, None, None, ["No OCR tokens found. Try clearer image."]

    # Rows
    rows = group_into_rows(df_tokens, y_tol=14)

    # Columns (x-boundaries)
    H, W = clean.shape[:2]
    b1 = 0.55 * W
    b2 = 0.70 * W
    b3 = 0.85 * W

    def assign_col(cx):
        if cx < b1: return "Item"
        if cx < b2: return "Rate"
        if cx < b3: return "Quantity"
        return "Subtotal"

    table_rows = []
    for r in rows:
        r = r.copy()
        r["col"] = r["cx"].apply(assign_col)
        row_dict = {}
        for col in ["Item","Rate","Quantity","Subtotal"]:
            part = r[r["col"] == col].sort_values("cx")["text"].tolist()
            row_dict[col] = " ".join(part).strip()
        table_rows.append(row_dict)

    df_table = pd.DataFrame(table_rows)

    # Filter noise rows
    bad_words = [
        "sales receipt","order","date","time","cashier","thank you",
        "subtotal","total","rate","quantity","item","tax","change",
        "family mart","carlsbad","ca"
    ]

    def is_real_item_row(row):
        item = str(row.get("Item","")).strip().lower()
        if item == "" or item == "nan":
            return False
        if any(w in item for w in bad_words):
            return False
        text_all = " ".join([str(row.get(c,"")) for c in ["Item","Rate","Quantity","Subtotal"]]).lower()
        return bool(re.search(r"\d", text_all))

    df_items2 = df_table[df_table.apply(is_real_item_row, axis=1)].copy().reset_index(drop=True)
    if df_items2.empty:
        return clean, df_table, None, None, ["No valid item rows found. Try different receipt."]

    # Parse mixed columns → numeric
    parsed = df_items2.apply(extract_row_fields, axis=1)
    df_final = pd.concat([df_items2, parsed], axis=1)
    df_final = df_final.dropna(subset=["Subtotal_num"]).reset_index(drop=True)

    # Category + Analysis
    df_final["Category"] = df_final["Item_clean"].apply(assign_category)

    summary = df_final.groupby("Category")["Subtotal_num"].sum().sort_values(ascending=False)
    pct = (summary / summary.sum() * 100).round(2)

    analysis_df = pd.DataFrame({"Category": summary.index, "Category_Total": summary.values, "Percent": pct.values})

    # Flags
    flags = []
    for r in analysis_df.itertuples(index=False):
        if r.Percent >= 35:
            flags.append(f"High spending in {r.Category} ({r.Percent}%).")
    if "Other" in analysis_df["Category"].values:
        other_pct = float(analysis_df.loc[analysis_df["Category"]=="Other", "Percent"].iloc[0])
        if other_pct >= 40:
            flags.append("‘Other’ category bohat zyada hai — categorization rules improve karo.")

    return clean, df_table, df_final, analysis_df, flags

def generate_advice(analysis_df, df_final, flags):
    total_spend = float(analysis_df["Category_Total"].sum())
    spend_summary = analysis_df.to_dict(orient="records")
    top_items = (
        df_final.sort_values("Subtotal_num", ascending=False)[["Item_clean","Category","Subtotal_num"]]
        .head(5)
        .to_dict(orient="records")
    )

    prompt = f"""
You are a budgeting assistant.

Total spend: {round(total_spend,2)}
Category summary: {spend_summary}
Top items: {top_items}
Flags: {flags}

Give:
1) 3 insights (bullets)
2) 3 actionable saving tips (bullets)
3) Simple budget plan for next week (categories + amounts)

Keep it short and practical.
"""
    out = llm(prompt, max_new_tokens=160, temperature=0.7, do_sample=True)[0]["generated_text"]
    return out

# -----------------------------
# UI
# -----------------------------
uploaded = st.file_uploader("Upload receipt image", type=["jpg","jpeg","png"])

if uploaded:
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    st.subheader("1) Original")
    st.image(img_rgb, use_container_width=True)

    clean, df_table, df_final, analysis_df, flags = run_pipeline(img_rgb)

    st.subheader("2) Preprocessed")
    st.image(clean, use_container_width=True)

    st.subheader("3) Raw Table (debug)")
    if df_table is not None:
        st.dataframe(df_table.head(25), use_container_width=True)
    else:
        st.warning("Table not created.")

    st.subheader("4) Extracted Items (Final)")
    if df_final is None or df_final.empty:
        st.error("No final items extracted.")
        st.write(flags)
        st.stop()

    st.dataframe(df_final[["Item_clean","Category","Rate_num","Qty_num","Subtotal_num"]], use_container_width=True)

    st.subheader("5) Category Summary")
    st.dataframe(analysis_df, use_container_width=True)

    st.subheader("6) Charts")
    fig1 = plt.figure()
    s = df_final.groupby("Category")["Subtotal_num"].sum().sort_values(ascending=False)
    s.plot(kind="bar")
    plt.title("Spending by Category")
    plt.ylabel("Amount")
    plt.xticks(rotation=30, ha="right")
    st.pyplot(fig1)

    fig2 = plt.figure()
    plt.pie(s.values, labels=s.index, autopct="%1.1f%%")
    plt.title("Category Share")
    st.pyplot(fig2)

    st.subheader("7) Flags")
    if flags:
        st.warning("\n".join(flags))
    else:
        st.success("No major overspending flags detected.")

    st.subheader("8) AI Budget Advice (GPT-2)")
    advice = generate_advice(analysis_df, df_final, flags)
    st.write(advice)

    st.download_button(
        "Download extracted_items.csv",
        df_final.to_csv(index=False).encode("utf-8"),
        file_name="extracted_items.csv",
        mime="text/csv"
    )
