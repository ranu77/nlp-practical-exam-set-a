import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

st.set_page_config(page_title="OTT Review Sentiment Analyzer", page_icon="🎬", layout="centered")

@st.cache_resource
def load_nltk_and_model():
    for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
        nltk.download(pkg, quiet=True)
    model = joblib.load("sentiment_pipeline.pkl")
    return model

model = load_nltk_and_model()
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess(text: str) -> str:
    text = re.sub(r"<.*?>", " ", str(text))
    text = text.lower()
    text = re.sub(r"(http|www)\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [lemmatizer.lemmatize(t) for t in word_tokenize(text) if t not in stop_words and len(t) > 1]
    return " ".join(tokens)

st.title("OTT Review Sentiment Analyzer")
st.write("Paste any movie or show review to predict whether it is Positive or Negative.")

with st.sidebar:
    st.header("About This Project")
    st.write(
        "Built for the NLP Practical Exam (Set A). "
        "Uses a trained TF-IDF + Logistic Regression pipeline saved from the 5,000-review IMDb sample."
    )
    st.subheader("Example Reviews")
    st.code("Absolutely loved this movie! Fantastic acting and emotional story.", language=None)
    st.code("Complete waste of time. Boring plot and terrible direction.", language=None)
    st.code("Not good at all, I expected much better from this cast.", language=None)

review_input = st.text_area("Enter a review:", height=140, placeholder="Type or paste a viewer review here...")

if st.button("Analyse", type="primary"):
    if not review_input.strip():
        st.warning("Please enter a review")
    else:
        cleaned = preprocess(review_input)
        pred = model.predict([cleaned])[0]
        probs = model.predict_proba([cleaned])[0]
        confidence = probs[pred] * 100
        label = "Positive" if pred == 1 else "Negative"

        if pred == 1:
            st.success(f"**Sentiment:** {label}  |  **Confidence:** {confidence:.1f}%")
        else:
            st.error(f"**Sentiment:** {label}  |  **Confidence:** {confidence:.1f}%")

        # Optional Bonus: Top 3 contributing words
        try:
            vec = model.named_steps["vec"]
            clf = model.named_steps["clf"]
            x_vec = vec.transform([cleaned])
            feature_names = np.array(vec.get_feature_names_out())
            coefs = clf.coef_[0]
            active_idx = x_vec.nonzero()[1]
            if len(active_idx) > 0:
                contribs = [(feature_names[i], float(x_vec[0, i] * coefs[i])) for i in active_idx]
                contribs.sort(key=lambda pair: abs(pair[1]), reverse=True)
                top3 = contribs[:3]
                st.subheader("Top Influencing Words")
                df_contrib = pd.DataFrame(top3, columns=["Word/Phrase", "Contribution"])
                st.bar_chart(df_contrib.set_index("Word/Phrase"))
        except Exception:
            pass

        # Optional Bonus: POS Tags Expander
        with st.expander("View POS Tags"):
            tokens = word_tokenize(review_input)
            tags = nltk.pos_tag(tokens)
            st.dataframe(pd.DataFrame(tags, columns=["Word", "POS Tag"]), use_container_width=True)
