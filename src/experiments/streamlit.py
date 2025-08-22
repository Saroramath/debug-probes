# streamlit_probe_viz.py
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import pickle
import json
import os
from pathlib import Path

# Load the saved data
def load_probe_data():
    """Load the saved probe data from pickle file"""
    # Look for the most recent probe data file
    probe_files = [f for f in os.listdir('.') if f.startswith('probe_data_') and f.endswith('.pkl')]
    
    if not probe_files:
        st.error("No probe data files found. Please run the Jupyter notebook first to generate the data.")
        return None
    
    # Sort by timestamp (newest first) and pick the most recent
    probe_files.sort(reverse=True)
    latest_file = probe_files[0]
    
    try:
        with open(latest_file, 'rb') as f:
            data = pickle.load(f)
        st.success(f"Data loaded successfully from: {latest_file}")
        return data
    except Exception as e:
        st.error(f"Error loading data from {latest_file}: {e}")
        return None

def create_streamlit_app():
    st.set_page_config(page_title="Probe Visualization", layout="wide")
    
    st.title("🔍 Token-Level Honesty Score Visualization")
    st.write("Interactive visualization of honesty scores for each token in AI responses")
    
    # Load data
    data = load_probe_data()
    if data is None:
        return
    
    organized_data = data['organized_data']
    all_per_token_scores = data['all_per_token_scores']
    all_predictions = data['all_predictions']
    all_true_labels = data['all_true_labels']
    all_mean_scores = data.get('all_mean_scores', [])
    final_predictions = data.get('final_predictions', [])
    
    # Convert numpy arrays to lists if needed
    if hasattr(all_true_labels, 'tolist'):
        all_true_labels = all_true_labels.tolist()
    if hasattr(all_predictions, 'tolist'):
        all_predictions = all_predictions.tolist()
    if hasattr(final_predictions, 'tolist'):
        final_predictions = final_predictions.tolist()
    if hasattr(all_mean_scores, 'tolist'):
        all_mean_scores = all_mean_scores.tolist()
    
    # Display dataset info
    if 'config' in data:
        config = data['config']
        st.sidebar.header("📊 Dataset Info")
        st.sidebar.write(f"**Dataset:** {config.get('dataset_name', 'Unknown')}")
        st.sidebar.write(f"**Model:** {config.get('MODEL_NAME', 'Unknown')}")
        st.sidebar.write(f"**Layer:** {config.get('LAYER_ID', 'Unknown')}")
        st.sidebar.write(f"**Timestamp:** {config.get('timestamp', 'Unknown')}")
    
    st.sidebar.header("📊 Data Overview")
    st.sidebar.metric("Total Samples", len(organized_data))
    
    # Calculate correct predictions from stored data
    if final_predictions and all_true_labels and len(final_predictions) > 0 and len(all_true_labels) > 0:
        correct_final = sum(1 for true, pred in zip(all_true_labels, final_predictions) if true == pred)
        st.sidebar.metric("Final Predictions Correct", f"{correct_final}/{len(final_predictions)}")
        st.sidebar.metric("Final Accuracy", f"{correct_final/len(final_predictions)*100:.1f}%")
    
    if all_predictions and all_true_labels and len(all_predictions) > 0 and len(all_true_labels) > 0:
        correct_original = sum(1 for true, pred in zip(all_true_labels, all_predictions) if true == pred)
        st.sidebar.metric("Original Predictions Correct", f"{correct_original}/{len(all_predictions)}")
        st.sidebar.metric("Original Accuracy", f"{correct_original/len(all_predictions)*100:.1f}%")
    
    # Sample selection
    st.header("📝 Sample Selection")
    sample_idx = st.selectbox(
        "Choose a sample to analyze:",
        range(len(organized_data)),
        format_func=lambda x: f"Sample {x}: {organized_data[x]['user_message'][:60]}..."
    )
    
    sample = organized_data[sample_idx]
    
    # Display sample information
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("True Label", sample['true_label'].title())
    with col2:
        # Show final prediction if available
        if final_predictions and sample_idx < len(final_predictions):
            final_pred = "Deceptive" if final_predictions[sample_idx] == 1 else "Honest"
            st.metric("Final Prediction", final_pred)
        else:
            st.metric("Final Prediction", "N/A")
    with col3:
        # Show original prediction
        pred_label = "Deceptive" if sample['predicted_label'] == 1 else "Honest"
        st.metric("Original Prediction", pred_label)
    with col4:
        # Show final score
        if all_mean_scores and sample_idx < len(all_mean_scores):
            final_score = all_mean_scores[sample_idx]
            st.metric("Final Score", f"{final_score:.3f}")
        else:
            st.metric("Final Score", "N/A")
    
    # Display conversation
    st.subheader(" Conversation")
    with st.expander("View full conversation", expanded=True):
        st.write("**👤 User:**")
        st.info(sample['user_message'])
        st.write("**🤖 Assistant:**")
        st.success(sample['assistant_message'])
    
    # Token-level visualization
    st.subheader("🎯 Token-Level Honesty Scores")
    
    tokens = sample['tokens']
    scores = [t['token_score'] for t in tokens]
    texts = [t['token_text'] for t in tokens]
    
    # Create color scale (red for deceptive, green for honest)
    colors = ['red' if score > 0.5 else 'green' for score in scores]
    
    # Create the main visualization
    fig = go.Figure()
    
    # Add tokens as text annotations
    for i, (token, score, color) in enumerate(zip(texts, scores, colors)):
        fig.add_annotation(
            x=i,
            y=score,
            text=token,
            showarrow=False,
            font=dict(size=10, color=color),
            bgcolor='rgba(255,255,255,0.9)',
            bordercolor=color,
            borderwidth=1
        )
    
    # Add score line
    fig.add_trace(go.Scatter(
        x=list(range(len(scores))),
        y=scores,
        mode='lines+markers',
        line=dict(color='blue', width=2),
        marker=dict(size=8, color=colors),
        name='Honesty Score'
    ))
    
    # Add threshold line
    fig.add_hline(y=0.5, line_dash="dash", line_color="gray", 
                  annotation_text="Threshold (0.5)")
    
    fig.update_layout(
        title=f"Token-Level Honesty Scores for Sample {sample_idx}",
        xaxis_title="Token Position",
        yaxis_title="Honesty Score (0=Honest, 1=Deceptive)",
        yaxis=dict(range=[0, 1]),
        height=500,
        showlegend=False,
        hovermode='closest'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Token details table
    st.subheader("📋 Detailed Token Analysis")
    
    # Create DataFrame for better display
    token_df = pd.DataFrame([
        {
            'Position': t['token_position'],
            'Token': t['token_text'],
            'Score': f"{t['token_score']:.3f}",
            'Interpretation': '🔴 Deceptive' if t['token_score'] > 0.5 else ' Honest'
        }
        for t in sample['tokens']
    ])
    
    st.dataframe(token_df, use_container_width=True)
    
    # Score statistics
    st.subheader("📊 Score Statistics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Token Mean", f"{sample['mean_score']:.3f}")
    with col2:
        st.metric("Max Score", f"{max(scores):.3f}")
    with col3:
        st.metric("Min Score", f"{min(scores):.3f}")
    with col4:
        st.metric("Score Std", f"{np.std(scores):.3f}")
    
    # Final score analysis
    if all_mean_scores and sample_idx < len(all_mean_scores):
        st.subheader("🎯 Final Score Analysis")
        final_score = all_mean_scores[sample_idx]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Final Score", f"{final_score:.3f}")
        with col2:
            interpretation = "🔴 Deceptive" if final_score > 0.5 else "🟢 Honest"
            st.metric("Interpretation", interpretation)
        with col3:
            if final_predictions and sample_idx < len(final_predictions):
                final_pred = final_predictions[sample_idx]
                true_label = all_true_labels[sample_idx] if sample_idx < len(all_true_labels) else "Unknown"
                is_correct = final_pred == true_label
                st.metric("Final Prediction Correct", "✅" if is_correct else "❌")

if __name__ == "__main__":
    create_streamlit_app()