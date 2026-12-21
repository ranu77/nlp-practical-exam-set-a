# NLP Practical Exam — Set A: Review Analytics

**Live App:** [nlp-practical-exam-set-a.streamlit.app](https://nlp-practical-exam-set-a.streamlit.app/)

End-to-end Natural Language Processing project covering **Steps 1–7** of Practical Exam Set A: text preprocessing & RegEx, BoW/TF-IDF/N-Grams, Word2Vec (CBoW & Skip-gram), sentiment classification, Heuristic vs. VADER vs. ML comparison, POS tagging, and a deployed Streamlit web app.

## Steps Covered
1. **Step 1:** NLP Fundamentals, Text Preprocessing & RegEx (`spam.csv`)
2. **Step 2:** Feature Extraction — BoW, TF-IDF & N-Grams (tiny corpus + `spam.csv`)
3. **Step 3:** Word Embeddings — Word2Vec CBoW & Skip-gram (`IMDB Dataset.csv`, 5,000 balanced sample)
4. **Step 4:** Text Classification Pipeline — BoW vs. TF-IDF vs. TF-IDF (1,2) vs. Avg Word2Vec
5. **Step 5:** Heuristic vs. VADER vs. ML Comparison & POS Tagging
6. **Step 6:** Streamlit Web App (`app.py`) & Deployment
7. **Step 7:** Results Summary, Written Reflection & `summary_report.md`

## Datasets
- **SMS Spam Collection (`spam.csv`):** [UCI Repository](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) / [Kaggle Mirror](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
- **IMDb 50K Movie Reviews (`IMDB Dataset.csv`):** [Kaggle Dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)

*(Note: CSV files are excluded via `.gitignore`.)*

## How to Run Locally
1. Create a virtual environment and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: `gensim` is only used in the notebook for Step 3 and is omitted from `requirements.txt` for Streamlit Community Cloud compatibility.)*
2. Place `spam.csv` and `IMDB Dataset.csv` in the project root, then run `NLP_Practical_Exam_SetA.ipynb` top-to-bottom to generate `word2vec_skipgram.model`, `sentiment_pipeline.pkl`, and plots in `outputs/`.
3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Results Summary Table
| Step / Topic | Dataset | Key Technique | Key Result |
| :--- | :--- | :--- | :--- |
| Step 1: Preprocessing | SMS Spam (5,572) | RegEx, NLTK, WordNetLemmatizer | Cleaned text; clear ham/spam length & top-word separation (`outputs/step1_*.png`) |
| Step 2: Feature Extraction | Tiny 4-doc + SMS | BoW, TF-IDF, N-Grams | Generated count, TF-IDF, and n-gram feature matrices |
| Step 3: Word2Vec | IMDb 5,000 sample | CBoW & Skip-gram | PCA shows clear positive vs. negative word clustering (`outputs/step3_word2vec_pca.png`) |
| Step 4: Classification | IMDb 5,000 sample | Logistic Regression Pipeline | Best: TF-IDF (1,2) — **86.6%** acc (TN: 422, FP: 78, FN: 56, TP: 444) |
| Step 5: Approaches & POS | IMDb 1,000 test | Heuristic, VADER, ML, `pos_tag` | Top adjectives plotted for pos/neg reviews (`outputs/step5_top_adjectives.png`) |
| Step 6: Streamlit App | `sentiment_pipeline.pkl` | Streamlit + joblib | Live at `nlp-practical-exam-set-a.streamlit.app` |