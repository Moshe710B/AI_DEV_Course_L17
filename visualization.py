"""
Visualization Module
Creates interactive 3D plots using Plotly
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict


class Visualizer:
    """Creates 3D visualizations for dimensionality reduction results"""

    def __init__(self, df: pd.DataFrame):
        """
        Initialize visualizer

        Args:
            df: DataFrame with sentence data
        """
        self.df = df
        self.color_map = {'L': 'red', 'H': 'blue', 'N': 'green'}
        self.category_names = {'L': 'Love', 'H': 'Half-hearted', 'N': 'Neutral'}

    def create_3d_visualization(
        self,
        pca_results: Dict,
        tsne_results: Dict,
        silhouette_scores: Dict,
        output_file: str = "embeddings_3d.html",
        top_n: int = 3
    ):
        """
        Create interactive 3D visualizations showing only top N sentences per category

        Args:
            pca_results: PCA results dictionary
            tsne_results: t-SNE results dictionary
            silhouette_scores: Silhouette scores dictionary
            output_file: Output HTML file path
            top_n: Number of top sentences to show per category (default: 3)
        """
        print(f"\nCreating 3D visualizations (showing top {top_n} per category)...")

        # Create subplots: 1 PCA + multiple t-SNE plots
        num_plots = 1 + len(tsne_results)
        cols = 2
        rows = (num_plots + 1) // 2

        subplot_titles = ['PCA (3 components)'] + [
            f't-SNE (perplexity={p})' for p in tsne_results.keys()
        ]

        fig = make_subplots(
            rows=rows,
            cols=cols,
            specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}]] * rows,
            subplot_titles=subplot_titles,
            vertical_spacing=0.15,
            horizontal_spacing=0.1
        )

        # Add PCA plot
        self._add_pca_traces(fig, pca_results, silhouette_scores, row=1, col=1, top_n=top_n)

        # Add t-SNE plots
        for idx, (perplexity, result) in enumerate(tsne_results.items(), start=2):
            row = (idx - 1) // cols + 1
            col = (idx - 1) % cols + 1
            self._add_tsne_traces(
                fig, result, perplexity, silhouette_scores, row=row, col=col, top_n=top_n
            )

        # Update layout
        fig.update_layout(
            title_text=f"PCA vs t-SNE: 3D Embeddings Visualization<br>"
                      f"<sub>Showing top {top_n} best-clustered sentences per category - Hover to see details</sub>",
            height=800 * rows,
            showlegend=True,
            legend=dict(x=1.05, y=0.5),
            font=dict(size=10)
        )

        # Update axes labels
        for i in range(1, num_plots + 1):
            row = (i - 1) // cols + 1
            col = (i - 1) % cols + 1

            fig.update_scenes(
                xaxis_title="Component 1" if i == 1 else "Dimension 1",
                yaxis_title="Component 2" if i == 1 else "Dimension 2",
                zaxis_title="Component 3" if i == 1 else "Dimension 3",
                row=row, col=col
            )

        # Save to HTML
        fig.write_html(output_file)
        print(f"Saved interactive 3D visualization to: {output_file}")

        return fig

    def _add_pca_traces(
        self,
        fig,
        pca_results: Dict,
        silhouette_scores: Dict,
        row: int,
        col: int,
        top_n: int = 3
    ):
        """Add PCA traces to subplot - only top N per category"""
        pca_data = pca_results['embeddings']

        for category in ['L', 'H', 'N']:
            # Get all indices for this category
            category_mask = self.df['Category'] == category
            category_indices = np.where(category_mask)[0]

            # Get silhouette scores for this category
            category_scores = silhouette_scores['PCA']['per_sample'][category_indices]

            # Get top N indices based on silhouette scores
            top_n_local_indices = np.argsort(category_scores)[-top_n:][::-1]
            top_indices = category_indices[top_n_local_indices]

            # Get data for top N sentences
            hover_text = [
                f"Category: {self.category_names[category]}<br>"
                f"Sentence: {self.df.iloc[i]['Sentence'][:100]}...<br>"
                f"Silhouette: {silhouette_scores['PCA']['per_sample'][i]:.4f}<br>"
                f"Rank: #{rank+1} in {self.category_names[category]}"
                for rank, i in enumerate(top_indices)
            ]

            fig.add_trace(
                go.Scatter3d(
                    x=pca_data[top_indices, 0],
                    y=pca_data[top_indices, 1],
                    z=pca_data[top_indices, 2],
                    mode='markers+text',
                    marker=dict(size=10, color=self.color_map[category], opacity=0.8),
                    text=[str(i+1) for i in top_indices],
                    textposition='top center',
                    name=self.category_names[category],
                    hovertext=hover_text,
                    hoverinfo='text',
                    legendgroup=category,
                    showlegend=True
                ),
                row=row, col=col
            )

    def _add_tsne_traces(
        self,
        fig,
        tsne_result: Dict,
        perplexity: int,
        silhouette_scores: Dict,
        row: int,
        col: int,
        top_n: int = 3
    ):
        """Add t-SNE traces to subplot - only top N per category"""
        tsne_data = tsne_result['embeddings']
        method_key = f'tSNE_perplexity_{perplexity}'

        for category in ['L', 'H', 'N']:
            # Get all indices for this category
            category_mask = self.df['Category'] == category
            category_indices = np.where(category_mask)[0]

            # Get silhouette scores for this category
            category_scores = silhouette_scores[method_key]['per_sample'][category_indices]

            # Get top N indices based on silhouette scores
            top_n_local_indices = np.argsort(category_scores)[-top_n:][::-1]
            top_indices = category_indices[top_n_local_indices]

            # Get data for top N sentences
            hover_text = [
                f"Category: {self.category_names[category]}<br>"
                f"Sentence: {self.df.iloc[i]['Sentence'][:100]}...<br>"
                f"Silhouette: {silhouette_scores[method_key]['per_sample'][i]:.4f}<br>"
                f"Rank: #{rank+1} in {self.category_names[category]}"
                for rank, i in enumerate(top_indices)
            ]

            fig.add_trace(
                go.Scatter3d(
                    x=tsne_data[top_indices, 0],
                    y=tsne_data[top_indices, 1],
                    z=tsne_data[top_indices, 2],
                    mode='markers+text',
                    marker=dict(size=10, color=self.color_map[category], opacity=0.8),
                    text=[str(i+1) for i in top_indices],
                    textposition='top center',
                    name=self.category_names[category],
                    hovertext=hover_text,
                    hoverinfo='text',
                    legendgroup=category,
                    showlegend=False
                ),
                row=row, col=col
            )
