
import streamlit as st
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==========================================
# 1. CẤU HÌNH
# ==========================================

st.set_page_config(
    page_title="Twitter Sentiment Analysis",
    page_icon="💬",
    layout="wide"
)

MODEL_ID = "mth2o20/twitter-sentiment-roberta"

LABELS = ["Negative", "Neutral", "Positive"]

# ==========================================
# 2. NẠP MÔ HÌNH
# ==========================================

@st.cache_resource
def load_model():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID
    ).to(device)

    model.eval()

    return tokenizer, model, device


# ==========================================
# 3. DỰ ĐOÁN CẢM XÚC
# ==========================================

def predict_sentiment(text, tokenizer, model, device):

    inputs = tokenizer(
        text.strip(),
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = F.softmax(outputs.logits, dim=1)[0]

    predicted_index = torch.argmax(probabilities).item()

    scores = {
        LABELS[i]: float(probabilities[i].item())
        for i in range(3)
    }

    return LABELS[predicted_index], scores


# ==========================================
# 4. GIAO DIỆN
# ==========================================

st.title("💬 Twitter Sentiment Analysis")

st.subheader("Hệ thống phân tích cảm xúc trên nền tảng Twitter")

st.write(
    "Ứng dụng sử dụng mô hình Twitter-RoBERTa "
    "để phân loại tweet thành ba nhóm cảm xúc."
)

st.divider()

with st.spinner("Đang tải mô hình Twitter-RoBERTa..."):
    tokenizer, model, device = load_model()

st.success("Mô hình đã sẵn sàng!")

tweet = st.text_area(
    "Nội dung Tweet",
    placeholder="Nhập nội dung tweet cần phân tích...",
    height=150
)

if st.button("🔍 Phân tích cảm xúc", type="primary"):

    if not tweet.strip():
        st.warning("Vui lòng nhập nội dung tweet!")

    else:
        with st.spinner("Đang phân tích..."):
            sentiment, scores = predict_sentiment(
                tweet, tokenizer, model, device
            )

        st.divider()

        st.subheader("Kết quả phân tích")

        if sentiment == "Positive":
            st.success(f"🟢 {sentiment}")
        elif sentiment == "Negative":
            st.error(f"🔴 {sentiment}")
        else:
            st.info(f"⚪ {sentiment}")

        st.subheader("Xác suất dự đoán")

        st.bar_chart(scores, horizontal=True)

        for label, probability in scores.items():
            st.write(f"**{label}: {probability:.2%}**")

st.divider()

st.caption(
    "Powered by Fine-tuned Twitter-RoBERTa | "
    "Twitter Sentiment Analysis Project"
)
