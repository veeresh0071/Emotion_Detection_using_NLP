import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

# Emotion mapping
emotion_map = {
    0: 'sadness',
    1: 'anger',
    2: 'love',
    3: 'surprise',
    4: 'fear',
    5: 'joy'
}

# Page config
st.set_page_config(
    page_title="Emotion Analysis",
    page_icon="😊",
    layout="wide"
)

# Title
st.title("🎭 Emotion/Sentiment Analysis")
st.markdown("Analyze the emotion in your text using NLP")

# Sidebar
st.sidebar.header("About")
st.sidebar.info(
    "This application uses Natural Language Processing to detect emotions in text. "
    "It can identify 6 different emotions: Joy, Sadness, Anger, Fear, Love, and Surprise."
)

@st.cache_resource
def load_or_train_model():
    """Load existing model or train a new one"""
    if os.path.exists('model.pkl') and os.path.exists('vectorizer.pkl'):
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    else:
        # Load and prepare data
        df = pd.read_csv('train.txt', sep=';', header=None, names=['text', 'emotion'])
        
        # Map emotions to numbers
        unique_emotions = df['emotion'].unique()
        emotion_numbers = {emo: i for i, emo in enumerate(unique_emotions)}
        df['emotion'] = df['emotion'].map(emotion_numbers)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            df['text'], df['emotion'], test_size=0.2, random_state=42
        )
        
        # Vectorize
        vectorizer = TfidfVectorizer(max_features=5000)
        X_train_vec = vectorizer.fit_transform(X_train)
        
        # Train model
        model = MultinomialNB()
        model.fit(X_train_vec, y_train)
        
        # Save model
        with open('model.pkl', 'wb') as f:
            pickle.dump(model, f)
        with open('vectorizer.pkl', 'wb') as f:
            pickle.dump(vectorizer, f)
        
        return model, vectorizer

# Load model
with st.spinner("Loading model..."):
    model, vectorizer = load_or_train_model()

# Main interface
tab1, tab2 = st.tabs(["🔍 Analyze Text", "📊 Batch Analysis"])

with tab1:
    st.header("Single Text Analysis")
    
    user_input = st.text_area(
        "Enter your text here:",
        placeholder="Type or paste your text here...",
        height=150
    )
    
    col1, col2 = st.columns([1, 4])
    with col1:
        analyze_btn = st.button("Analyze Emotion", type="primary")
    
    if analyze_btn and user_input:
        # Vectorize input
        input_vec = vectorizer.transform([user_input])
        
        # Predict
        prediction = model.predict(input_vec)[0]
        probabilities = model.predict_proba(input_vec)[0]
        
        # Display results
        st.markdown("---")
        st.subheader("Results")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            emotion = emotion_map[prediction]
            emoji_map = {
                'joy': '😊',
                'sadness': '😢',
                'anger': '😠',
                'fear': '😨',
                'love': '❤️',
                'surprise': '😲'
            }
            st.markdown(f"### Detected Emotion")
            st.markdown(f"# {emoji_map.get(emotion, '😐')} {emotion.upper()}")
        
        with col2:
            st.markdown("### Confidence Scores")
            prob_df = pd.DataFrame({
                'Emotion': [emotion_map[i] for i in range(len(probabilities))],
                'Probability': probabilities
            }).sort_values('Probability', ascending=False)
            
            for idx, row in prob_df.iterrows():
                st.progress(row['Probability'], text=f"{row['Emotion'].capitalize()}: {row['Probability']:.2%}")

with tab2:
    st.header("Batch Text Analysis")
    st.markdown("Upload a CSV file with a 'text' column to analyze multiple texts at once")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
    
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            
            if 'text' not in batch_df.columns:
                st.error("CSV must contain a 'text' column")
            else:
                st.success(f"Loaded {len(batch_df)} texts")
                
                if st.button("Analyze All"):
                    with st.spinner("Analyzing..."):
                        # Vectorize and predict
                        batch_vec = vectorizer.transform(batch_df['text'])
                        predictions = model.predict(batch_vec)
                        batch_df['predicted_emotion'] = [emotion_map[p] for p in predictions]
                        
                        # Display results
                        st.subheader("Results")
                        st.dataframe(batch_df, use_container_width=True)
                        
                        # Summary
                        st.subheader("Summary")
                        emotion_counts = batch_df['predicted_emotion'].value_counts()
                        st.bar_chart(emotion_counts)
                        
                        # Download results
                        csv = batch_df.to_csv(index=False)
                        st.download_button(
                            "Download Results",
                            csv,
                            "emotion_analysis_results.csv",
                            "text/csv"
                        )
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")

# Footer
st.markdown("---")
st.markdown("Built with Streamlit • Powered by Machine Learning")
