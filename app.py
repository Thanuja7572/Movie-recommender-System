import streamlit as st
import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Page setup ---
st.set_page_config(page_title="🎬 Movie Recommender System", layout="centered")

# --- Load dataset safely ---
@st.cache_data
def load_data():
    if not os.path.exists("tmdb_5000_movies.csv"):
        st.error("❌ File 'tmdb_5000_movies.csv' not found. Please place it in the same folder as app.py.")
        return pd.DataFrame(columns=['title', 'overview'])

    try:
        df = pd.read_csv("tmdb_5000_movies.csv", encoding='utf-8')
        if df.empty:
            st.error("⚠️ The CSV file is empty. Please re-download it from Kaggle.")
            return pd.DataFrame(columns=['title', 'overview'])
        if 'title' not in df.columns or 'overview' not in df.columns:
            st.error("⚠️ The CSV file is missing 'title' or 'overview' columns.")
            return pd.DataFrame(columns=['title', 'overview'])
        df = df[['title', 'overview']].dropna().reset_index(drop=True)
        return df
    except Exception as e:
        st.error(f"Error loading CSV: {e}")
        return pd.DataFrame(columns=['title', 'overview'])

# --- Build TF-IDF model ---
@st.cache_resource
def build_model(df):
    if df.empty:
        return None
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['overview'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim

# --- Recommendation logic ---
def recommend_movie(title, df, cosine_sim, top_n=5):
    if df.empty or cosine_sim is None:
        return ["Dataset not loaded."]
    
    # Normalize title input
    title = title.strip().lower()
    df['title_lower'] = df['title'].str.lower()
    
    if title not in df['title_lower'].values:
        matches = df[df['title_lower'].str.contains(title)]
        if matches.empty:
            return [f"⚠️ Movie '{title}' not found. Try another title!"]
        else:
            st.info("Showing close matches:")
            return matches['title'].head(top_n).tolist()
    
    idx = df[df['title_lower'] == title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]
    movie_indices = [i[0] for i in sim_scores]
    return df['title'].iloc[movie_indices].tolist()

# --- Streamlit UI ---
st.title("🎥 Movie Recommender System")
st.markdown("Find movies similar to your favorite title using **TF-IDF** and **Cosine Similarity**.")

# Load data and model
df = load_data()
cosine_sim = build_model(df)

# User input
movie_name = st.text_input("🎬 Enter a movie title:", "The Dark Knight Rises")

# Recommend button
if st.button("🔍 Recommend"):
    recommendations = recommend_movie(movie_name, df, cosine_sim)
    st.subheader("🎯 Recommended Movies:")
    for i, rec in enumerate(recommendations, 1):
        st.write(f"{i}. {rec}")

st.caption("Built with ❤️ using Streamlit, Pandas & Scikit-learn.")
