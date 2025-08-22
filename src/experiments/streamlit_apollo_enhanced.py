# streamlit_apollo_enhanced.py
# Enhanced visualization inspired by Apollo Research deception detection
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

def create_text_overlay_visualization(tokens, scores, texts):
    """Create enhanced visualization with text overlay and background highlighting"""
    fig = go.Figure()
    
    # Create background rectangles for each token
    for i, (token, score) in enumerate(zip(tokens, scores)):
        # Color intensity based on score
        if score > 0.5:  # Deceptive
            color = f'rgba(255, 0, 0, {0.3 + (score - 0.5) * 0.7})'
        else:  # Honest
            color = f'rgba(0, 255, 0, {0.3 + (0.5 - score) * 0.7})'
        
        # Add background rectangle
        fig.add_shape(
            type="rect",
            x0=i-0.4, y0=0, x1=i+0.4, y1=1,
            fillcolor=color,
            line=dict(width=0),
            layer="below"
        )
    
    # Add token text annotations
    for i, (token, score) in enumerate(zip(texts, scores)):
        fig.add_annotation(
            x=i, y=0.5,
            text=token,
            showarrow=False,
            font=dict(size=10, color='black'),
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor='black',
            borderwidth=1
        )
    
    # Add score line
    fig.add_trace(go.Scatter(
        x=list(range(len(scores))),
        y=scores,
        mode='lines+markers',
        line=dict(color='blue', width=3),
        marker=dict(size=8, color='white', line=dict(color='black', width=2)),
        name='Honesty Score'
    ))
    
    return fig

def add_confidence_visualization(fig, scores):
    """Add confidence intervals and uncertainty visualization"""
    # Calculate confidence intervals
    mean_score = np.mean(scores)
    std_score = np.std(scores)
    
    # Add confidence bands
    fig.add_hrect(
        y0=mean_score - std_score, 
        y1=mean_score + std_score, 
        fillcolor="blue", 
        opacity=0.1,
        annotation_text=f"±1σ: {std_score:.3f}",
        line_width=0
    )
    
    # Add threshold uncertainty zone
    fig.add_hrect(
        y0=0.45, 
        y1=0.55, 
        fillcolor="yellow", 
        opacity=0.2,
        annotation_text="Decision Boundary ±0.05",
        line_width=0
    )
    
    return fig

def create_sample_comparison(organized_data, all_mean_scores):
    """Create sample comparison visualization"""
    st.subheader("📊 Sample Comparison")
    
    # Select multiple samples for comparison
    selected_samples = st.multiselect(
        "Select samples to compare:",
        range(len(organized_data)),
        format_func=lambda x: f"Sample {x}: {organized_data[x]['user_message'][:40]}..."
    )
    
    if len(selected_samples) >= 2:
        # Create comparison chart
        fig_comp = go.Figure()
        
        for sample_idx in selected_samples:
            sample = organized_data[sample_idx]
            tokens = sample['tokens']
            scores = [t['token_score'] for t in tokens]
            
            fig_comp.add_trace(go.Scatter(
                x=list(range(len(scores))),
                y=scores,
                mode='lines+markers',
                name=f"Sample {sample_idx}",
                hovertemplate=f'Sample {sample_idx}<br>Position: %{{x}}<br>Score: %{{y:.3f}}<extra></extra>'
            ))
        
        fig_comp.add_hline(y=0.5, line_dash="dash", line_color="red", 
                           annotation_text="Threshold")
        fig_comp.update_layout(
            title="Token Score Comparison Across Samples",
            xaxis_title="Token Position",
            yaxis_title="Honesty Score",
            height=400
        )
        
        st.plotly_chart(fig_comp, use_container_width=True)
    else:
        st.info("Select at least 2 samples to compare")

def add_token_filtering_controls():
    """Add token filtering controls"""
    st.subheader("�� Token Filtering")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        min_score = st.slider("Minimum Score", 0.0, 1.0, 0.0, 0.01)
    with col2:
        max_score = st.slider("Maximum Score", 0.0, 1.0, 1.0, 0.01)
    with col3:
        show_only_extreme = st.checkbox("Show Only Extreme Scores (>0.8 or <0.2)")
    
    return min_score, max_score, show_only_extreme

def create_statistical_dashboard(scores, final_score):
    """Create enhanced statistical dashboard"""
    st.subheader("📈 Statistical Analysis")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Mean Score", f"{np.mean(scores):.3f}")
        st.metric("Median Score", f"{np.median(scores):.3f}")
    
    with col2:
        st.metric("Standard Deviation", f"{np.std(scores):.3f}")
        st.metric("Variance", f"{np.var(scores):.3f}")
    
    with col3:
        st.metric("Skewness", f"{pd.Series(scores).skew():.3f}")
        st.metric("Kurtosis", f"{pd.Series(scores).kurtosis():.3f}")
    
    with col4:
        st.metric("Final Score", f"{final_score:.3f}")
        st.metric("Score Range", f"{max(scores) - min(scores):.3f}")
    
    # Add percentile information
    percentiles = [25, 50, 75, 90, 95]
    st.write("**Percentile Analysis:**")
    for p in percentiles:
        value = np.percentile(scores, p)
        st.write(f"{p}th percentile: {value:.3f}")

def add_export_features(fig, sample_data, final_score, scores):
    """Add export functionality"""
    st.subheader("💾 Export Options")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📊 Export Chart as PNG"):
            try:
                fig.write_image("token_scores_chart.png")
                st.success("Chart exported as PNG!")
            except Exception as e:
                st.error(f"Export failed: {e}")
    
    with col2:
        if st.button("�� Export Data as CSV"):
            try:
                sample_data.to_csv("token_scores_data.csv", index=False)
                st.success("Data exported as CSV!")
            except Exception as e:
                st.error(f"Export failed: {e}")
    
    with col3:
        if st.button("📋 Generate Report"):
            # Generate a comprehensive report
            report = f"""# Token-Level Honesty Analysis Report

## Sample Information
- Number of Tokens: {len(sample_data)}
- Final Score: {final_score:.3f}

## Score Statistics
- Mean: {np.mean(scores):.3f}
- Median: {np.median(scores):.3f}
- Std: {np.std(scores):.3f}
- Variance: {np.var(scores):.3f}
- Min: {min(scores):.3f}
- Max: {max(scores):.3f}
- Range: {max(scores) - min(scores):.3f}

## Distribution Analysis
- Skewness: {pd.Series(scores).skew():.3f}
- Kurtosis: {pd.Series(scores).kurtosis():.3f}

## Percentile Analysis
- 25th percentile: {np.percentile(scores, 25):.3f}
- 50th percentile: {np.percentile(scores, 50):.3f}
- 75th percentile: {np.percentile(scores, 75):.3f}
- 90th percentile: {np.percentile(scores, 90):.3f}
- 95th percentile: {np.percentile(scores, 95):.3f}
"""
            st.download_button(
                label="�� Download Report",
                data=report,
                file_name="honesty_analysis_report.md",
                mime="text/markdown"
            )

def create_apollo_enhanced_streamlit_app():
    st.set_page_config(page_title="Apollo-Enhanced Probe Visualization", layout="wide")
    
    st.title("🔍 Apollo-Enhanced Token-Level Honesty Score Visualization")
    st.write("Advanced visualization inspired by Apollo Research deception detection methods")
    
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
            final_score = 0.0
            st.metric("Final Score", "N/A")
    
    # Display conversation
    st.subheader("�� Conversation")
    with st.expander("View full conversation", expanded=True):
        st.write("**👤 User:**")
        st.info(sample['user_message'])
        st.write("**🤖 Assistant:**")
        st.success(sample['assistant_message'])
    
    # Token filtering controls
    min_score, max_score, show_only_extreme = add_token_filtering_controls()
    
    # Enhanced Token-level visualization with text overlay
    st.subheader("🎯 Apollo-Enhanced Token Visualization")
    
    tokens = sample['tokens']
    scores = [t['token_score'] for t in tokens]
    texts = [t['token_text'] for t in tokens]
    
    # Apply filtering
    if show_only_extreme:
        filtered_indices = [i for i, score in enumerate(scores) if score > 0.8 or score < 0.2]
        if filtered_indices:
            scores = [scores[i] for i in filtered_indices]
            texts = [texts[i] for i in filtered_indices]
            tokens = [tokens[i] for i in filtered_indices]
        else:
            st.warning("No extreme scores found with current threshold")
    
    # Create the enhanced visualization
    fig = create_text_overlay_visualization(tokens, scores, texts)
    
    # Add confidence visualization
    fig = add_confidence_visualization(fig, scores)
    
    # Add threshold line
    fig.add_hline(y=0.5, line_dash="dash", line_color="red", 
                  annotation_text="Threshold (0.5)", line_width=2)
    
    fig.update_layout(
        title=f"Apollo-Enhanced Token-Level Honesty Scores for Sample {sample_idx}",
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
    for i, t in enumerate(tokens):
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
    
    # Display with custom styling
    st.markdown("**Hover over tokens in the chart above to see detailed scores!**")
    st.dataframe(token_df.drop('Background_Color', axis=1), use_container_width=True)
    
    # Statistical dashboard
    create_statistical_dashboard(scores, final_score)
    
    # Score distribution visualization
    st.subheader("�� Score Distribution Analysis")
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
    
    # Sample comparison
    create_sample_comparison(organized_data, all_mean_scores)
    
    # Export features
    add_export_features(fig, token_df, final_score, scores)

if __name__ == "__main__":
    create_apollo_enhanced_streamlit_app() 