# streamlit_enhanced_probe_viz.py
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

def create_enhanced_streamlit_app():
    st.set_page_config(page_title="Enhanced Probe Visualization", layout="wide")
    
    st.title("🔍 Enhanced Token-Level Honesty Score Visualization")
    st.write("Interactive visualization with token hovering and score-based highlighting")
    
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
    
    # Enhanced Token-level visualization with hovering
    st.subheader("🎯 Enhanced Token-Level Honesty Scores")
    
    tokens = sample['tokens']
    scores = [t['token_score'] for t in tokens]
    texts = [t['token_text'] for t in tokens]
    
    # Create enhanced color scale with intensity based on score
    def get_token_color(score):
        """Get color and intensity based on score"""
        if score > 0.5:  # Deceptive
            intensity = min(0.8 + (score - 0.5) * 0.4, 1.0)  # 0.8 to 1.0
            return f'rgba(255, 0, 0, {intensity})'  # Red with varying opacity
        else:  # Honest
            intensity = min(0.8 + (0.5 - score) * 0.4, 1.0)  # 0.8 to 1.0
            return f'rgba(0, 255, 0, {intensity})'  # Green with varying opacity
    
    colors = [get_token_color(score) for score in scores]
    
    # Create the enhanced visualization
    fig = go.Figure()
    
    # Add tokens as scatter points with enhanced hover information
    fig.add_trace(go.Scatter(
        x=list(range(len(scores))),
        y=scores,
        mode='markers+text',
        text=texts,
        textposition='top center',
        textfont=dict(size=12, color='black'),
        marker=dict(
            size=20,
            color=colors,
            line=dict(color='black', width=1),
            symbol='circle'
        ),
        name='Tokens',
        hovertemplate='<b>Token:</b> %{text}<br>' +
                     '<b>Score:</b> %{y:.3f}<br>' +
                     '<b>Position:</b> %{x}<br>' +
                     '<b>Interpretation:</b> %{customdata}<br>' +
                     '<extra></extra>',
        customdata=[f"{'🔴 Deceptive' if score > 0.5 else '🟢 Honest'} ({score:.3f})" for score in scores]
    ))
    
    # Add score line
    fig.add_trace(go.Scatter(
        x=list(range(len(scores))),
        y=scores,
        mode='lines',
        line=dict(color='blue', width=3),
        name='Score Trend',
        hovertemplate='<b>Position:</b> %{x}<br>' +
                     '<b>Score:</b> %{y:.3f}<br>' +
                     '<extra></extra>'
    ))
    
    # Add threshold line
    fig.add_hline(y=0.5, line_dash="dash", line_color="gray", 
                  annotation_text="Threshold (0.5)", line_width=2)
    
    # Add confidence bands
    fig.add_hrect(y0=0.4, y1=0.6, fillcolor="yellow", opacity=0.1, 
                  annotation_text="Uncertainty Zone", line_width=0)
    
    fig.update_layout(
        title=f"Enhanced Token-Level Honesty Scores for Sample {sample_idx}",
        xaxis_title="Token Position",
        yaxis_title="Honesty Score (0=Honest, 1=Deceptive)",
        yaxis=dict(range=[0, 1]),
        height=600,
        showlegend=True,
        hovermode='closest',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Enhanced Token details table with highlighting
    st.subheader("📋 Enhanced Token Analysis")
    
    # Create DataFrame with enhanced styling
    token_data = []
    for i, t in enumerate(sample['tokens']):
        score = t['token_score']
        if score > 0.5:
            interpretation = '🔴 Deceptive'
            bg_color = f'rgba(255, 0, 0, {min(0.3 + (score - 0.5) * 0.7, 0.8)})'
        else:
            interpretation = '🟢 Honest'
            bg_color = f'rgba(0, 255, 0, {min(0.3 + (0.5 - score) * 0.7, 0.8)})'
        
        token_data.append({
            'Position': t['token_position'],
            'Token': t['token_text'],
            'Score': f"{score:.3f}",
            'Interpretation': interpretation,
            'Background_Color': bg_color
        })
    
    token_df = pd.DataFrame(token_data)
    
    # Apply custom styling
    def highlight_scores(df):
        styles = []
        for _, row in df.iterrows():
            styles.append({
                'background-color': row['Background_Color'],
                'color': 'black',
                'font-weight': 'bold',
                'border': '1px solid black'
            })
        return styles
    
    # Display with custom styling
    st.markdown("**Hover over tokens in the chart above to see detailed scores!**")
    st.dataframe(token_df.drop('Background_Color', axis=1), use_container_width=True)
    
    # Score statistics with enhanced visualization
    st.subheader("📊 Enhanced Score Statistics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Token Mean", f"{sample['mean_score']:.3f}")
    with col2:
        st.metric("Max Score", f"{max(scores):.3f}")
    with col3:
        st.metric("Min Score", f"{min(scores):.3f}")
    with col4:
        st.metric("Score Std", f"{np.std(scores):.3f}")
    
    # Score distribution visualization
    st.subheader("�� Score Distribution")
    col1, col2 = st.columns(2)
    
    with col1:
        # Histogram of token scores
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(
            x=scores,
            nbinsx=20,
            marker_color='lightblue',
            opacity=0.7,
            name='Token Scores'
        ))
        fig_hist.add_vline(x=0.5, line_dash="dash", line_color="red", 
                          annotation_text="Threshold")
        fig_hist.update_layout(
            title="Distribution of Token Scores",
            xaxis_title="Score",
            yaxis_title="Frequency",
            height=300
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    
    with col2:
        # Box plot
        fig_box = go.Figure()
        fig_box.add_trace(go.Box(
            y=scores,
            name='Token Scores',
            boxpoints='outliers',
            marker_color='lightgreen'
        ))
        fig_box.add_hline(y=0.5, line_dash="dash", line_color="red", 
                         annotation_text="Threshold")
        fig_box.update_layout(
            title="Token Score Distribution",
            yaxis_title="Score",
            height=300
        )
        st.plotly_chart(fig_box, use_container_width=True)
    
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
    create_enhanced_streamlit_app() 