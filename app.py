import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@st.cache_data
def load_data():

    movies_data = pd.read_pickle("movies.pkl")

    combined_features = (
        movies_data['genres'] + ' ' +
        movies_data['keywords'] + ' ' +
        movies_data['overview'] + ' ' +
        movies_data['cast'] + ' ' +
        movies_data['director']
    )

    vectorizer = TfidfVectorizer()

    feature_vectors = vectorizer.fit_transform(
        combined_features
    )

    similarity = cosine_similarity(
        feature_vectors
    )

    return movies_data, similarity


movies_data, similarity = load_data()

st.title("🎬 Movie Recommendation System")

selected_movie = st.selectbox(
    "Choose a movie",
    movies_data['title'].values
)

if st.button("Recommend"):

    index_of_movie = movies_data[
        movies_data.title == selected_movie
    ]['index'].values[0]

    similarity_score = list(
        enumerate(similarity[index_of_movie])
    )

    sorted_similar_movies = sorted(
        similarity_score,
        key=lambda x: x[1],
        reverse=True
    )

    st.subheader("Movies Suggested For You")

    i = 1

    for movie in sorted_similar_movies:

        index = movie[0]

        title_from_index = movies_data[
            movies_data.index == index
        ]['title'].values[0]

        if i < 11:

            st.write(f"{i}. {title_from_index}")

            i += 1