# Summary Report — NLP Practical Exam (Set A)

## Business Problem & Datasets
As a Junior NLP Engineer on the content analytics team of an Indian OTT streaming platform, the objective was to build an end-to-end review analytics system that cleans raw user text, converts it into numeric features, classifies viewer sentiment as **Positive** or **Negative**, and exposes the model through a simple Streamlit web app. Two datasets were used:
1. **SMS Spam Collection (`spam.csv`, 5,572 messages):** Used in Steps 1 and 2 for RegEx exploration, preprocessing, stemming vs. lemmatization, and comparing BoW, TF-IDF, and N-gram feature representations.
2. **IMDb 50K Movie Reviews (`IMDB Dataset.csv`, balanced 5,000-review sample):** Used in Steps 3 to 6 for Word2Vec embeddings, sentiment classification, rule-based/VADER/ML comparison, POS tagging, and Streamlit deployment.

## Text Cleaning & Feature Engineering
Raw text was cleaned using a modular `clean_text()` pipeline: lowercasing, HTML tag removal (`re.sub(r'<.*?>', ' ', text)`), URL removal, non-letter stripping, NLTK tokenisation (`word_tokenize`), English stop-word removal, and WordNet lemmatization. Across Step 2, CountVectorizer (BoW), TfidfVectorizer, and N-gram `(1,2)` matrices were built on both a tiny 4-sentence corpus and the SMS Spam dataset, illustrating how TF-IDF down-weights common words and how bigrams retain negation cues such as `not good`.

## Embeddings, Classification & Best Model
In Step 3, both **CBoW (`sg=0`)** and **Skip-gram (`sg=1`)** Word2Vec models (100 dimensions, window 5, min_count 5) were trained on the 5,000-review IMDb sample, and Skip-gram vectors were visualized in 2D via PCA and saved as `word2vec_skipgram.model`. In Step 4, four Logistic Regression classifiers (80/20 stratified split) were evaluated: BoW, TF-IDF, TF-IDF `(1,2)`, and averaged Word2Vec. Typically, **TF-IDF with N-grams `(1,2)`** achieves the strongest balance of accuracy and F1-score (~82–88%) on a 5,000-review sample, outperforming averaged Word2Vec (~70–80%) because TF-IDF retains exact n-gram cues without losing signal by averaging vectors across long reviews. The winning pipeline was saved to `sentiment_pipeline.pkl`.

## Comparing NLP Approaches
In Step 5, three approaches were tested on the 1,000-review test split: a hand-written **Heuristic** lexicon (no training data), **NLTK VADER** (pre-built API-style tool), and the trained **ML Pipeline**. Heuristic rules provide an instant baseline but struggle with negation and unseen words; VADER handles punctuation and negation without training; the ML pipeline delivers the highest domain-specific accuracy once labeled data is available. POS tagging (`JJ` adjectives) further highlighted clear descriptive differences between positive and negative reviews.

## Streamlit App & Next Steps
The deployed `app.py` loads `sentiment_pipeline.pkl` with `@st.cache_resource`, predicts Positive/Negative sentiment with confidence percentage, guards against empty inputs, includes 3 sidebar example reviews, and provides optional POS-tagging and top-word contribution views. Next steps include collecting larger OTT review data, handling Hinglish code-mixing, and fine-tuning a pretrained Transformer model.
