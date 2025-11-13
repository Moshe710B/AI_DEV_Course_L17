"""
PCA and t-SNE Analysis of Sentence Embeddings
Demonstrates dimensionality reduction techniques on relationship sentences
using OpenAI embeddings with 3D visualizations
"""

import pandas as pd
import numpy as np
from openai import OpenAI
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, silhouette_samples
import os
from typing import List, Tuple, Dict
import json


class SentenceEmbeddingAnalysis:
    """Main class for analyzing sentence embeddings with PCA and t-SNE"""

    def __init__(self, api_key: str, embedding_model: str = "text-embedding-3-small"):
        """Initialize with OpenAI API key and embedding model"""
        self.client = OpenAI(api_key=api_key)
        self.embedding_model = embedding_model
        self.df = None
        self.embeddings = None
        self.pca_results = None
        self.tsne_results = {}

    def load_data(self, csv_path: str) -> pd.DataFrame:
        """Load sentences from CSV file"""
        print(f"Loading data from {csv_path}...")
        self.df = pd.read_csv(csv_path)
        # Clean column names
        self.df.columns = self.df.columns.str.strip()
        # Rename if needed
        if 'Senence' in self.df.columns:
            self.df = self.df.rename(columns={'Senence': 'Sentence'})
        print(f"Loaded {len(self.df)} sentences")
        print(f"Categories: {self.df['Category'].value_counts().to_dict()}")
        return self.df

    def get_embeddings(self, cache_file: str = "embeddings_cache.json") -> np.ndarray:
        """Get embeddings from OpenAI API with caching"""
        # Try to load from cache
        if os.path.exists(cache_file):
            print(f"Loading embeddings from cache: {cache_file}")
            with open(cache_file, 'r') as f:
                cache_data = json.load(f)
                self.embeddings = np.array(cache_data['embeddings'])
                print(f"Loaded cached embeddings with shape: {self.embeddings.shape}")
                return self.embeddings

        # Generate new embeddings
        print(f"Generating embeddings using {self.embedding_model}...")
        sentences = self.df['Sentence'].tolist()

        embeddings_list = []
        for idx, sentence in enumerate(sentences):
            print(f"  Processing {idx+1}/{len(sentences)}: {sentence[:50]}...")
            response = self.client.embeddings.create(
                input=sentence,
                model=self.embedding_model
            )
            embeddings_list.append(response.data[0].embedding)

        self.embeddings = np.array(embeddings_list)
        print(f"Generated embeddings with shape: {self.embeddings.shape}")

        # Cache the results
        cache_data = {
            'model': self.embedding_model,
            'embeddings': self.embeddings.tolist()
        }
        with open(cache_file, 'w') as f:
            json.dump(cache_data, f)
        print(f"Cached embeddings to {cache_file}")

        return self.embeddings

    def apply_pca(self, n_components: int = 3) -> Tuple[np.ndarray, PCA]:
        """Apply PCA dimensionality reduction"""
        print(f"\nApplying PCA with {n_components} components...")
        pca = PCA(n_components=n_components)
        pca_embeddings = pca.fit_transform(self.embeddings)

        # Calculate variance explained
        variance_explained = pca.explained_variance_ratio_
        cumulative_variance = np.cumsum(variance_explained)

        print(f"Variance explained by each component:")
        for i, var in enumerate(variance_explained):
            print(f"  PC{i+1}: {var*100:.2f}%")
        print(f"Cumulative variance explained: {cumulative_variance[-1]*100:.2f}%")

        self.pca_results = {
            'embeddings': pca_embeddings,
            'model': pca,
            'variance_explained': variance_explained,
            'cumulative_variance': cumulative_variance
        }

        return pca_embeddings, pca

    def apply_tsne(self, perplexities: List[int] = [5, 15, 30]) -> Dict:
        """Apply t-SNE with different perplexity values"""
        print(f"\nApplying t-SNE with perplexities: {perplexities}...")

        for perplexity in perplexities:
            print(f"  Running t-SNE with perplexity={perplexity}...")
            tsne = TSNE(
                n_components=3,
                perplexity=perplexity,
                random_state=42,
                n_iter=1000,
                verbose=0
            )
            tsne_embeddings = tsne.fit_transform(self.embeddings)

            self.tsne_results[perplexity] = {
                'embeddings': tsne_embeddings,
                'model': tsne
            }

        return self.tsne_results

    def calculate_silhouette_scores(self) -> Dict:
        """Calculate silhouette scores for PCA and t-SNE results"""
        print("\nCalculating silhouette scores...")

        # Convert categories to numeric labels
        category_mapping = {'L': 0, 'H': 1, 'N': 2}
        labels = self.df['Category'].map(category_mapping).values

        scores = {}

        # PCA silhouette score
        if self.pca_results:
            pca_score = silhouette_score(self.pca_results['embeddings'], labels)
            pca_samples = silhouette_samples(self.pca_results['embeddings'], labels)
            scores['PCA'] = {
                'overall': pca_score,
                'per_sample': pca_samples
            }
            print(f"  PCA Silhouette Score: {pca_score:.4f}")

        # t-SNE silhouette scores
        for perplexity, result in self.tsne_results.items():
            tsne_score = silhouette_score(result['embeddings'], labels)
            tsne_samples = silhouette_samples(result['embeddings'], labels)
            scores[f'tSNE_perplexity_{perplexity}'] = {
                'overall': tsne_score,
                'per_sample': tsne_samples
            }
            print(f"  t-SNE (perplexity={perplexity}) Silhouette Score: {tsne_score:.4f}")

        return scores

    def identify_best_clustered(self, silhouette_scores: Dict, top_n: int = 3) -> Dict:
        """Identify best clustered sentences for each category"""
        print(f"\nIdentifying top {top_n} best clustered sentences per category...")

        best_sentences = {}

        for method, scores in silhouette_scores.items():
            per_sample_scores = scores['per_sample']
            self.df[f'{method}_silhouette'] = per_sample_scores

            method_best = {}
            for category in ['L', 'H', 'N']:
                category_df = self.df[self.df['Category'] == category].copy()
                category_df = category_df.nlargest(top_n, f'{method}_silhouette')

                method_best[category] = category_df[['Sentence', f'{method}_silhouette']].to_dict('records')

                print(f"\n  {method} - Category {category} (top {top_n}):")
                for idx, row in enumerate(category_df.itertuples(), 1):
                    sentence = getattr(row, 'Sentence')
                    score = getattr(row, f'{method}_silhouette')
                    print(f"    {idx}. [{score:.4f}] {sentence[:60]}...")

            best_sentences[method] = method_best

        return best_sentences

    def create_3d_visualization(self, silhouette_scores: Dict, output_file: str = "embeddings_3d.html"):
        """Create interactive 3D visualizations using Plotly"""
        print(f"\nCreating 3D visualizations...")

        # Color mapping for categories
        color_map = {'L': 'red', 'H': 'blue', 'N': 'green'}
        category_names = {'L': 'Love', 'H': 'Half-hearted', 'N': 'Neutral'}

        # Create subplots: 1 PCA + multiple t-SNE plots
        num_plots = 1 + len(self.tsne_results)
        cols = 2
        rows = (num_plots + 1) // 2

        subplot_titles = ['PCA (3 components)'] + [f't-SNE (perplexity={p})' for p in self.tsne_results.keys()]

        fig = make_subplots(
            rows=rows,
            cols=cols,
            specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}]] * rows,
            subplot_titles=subplot_titles,
            vertical_spacing=0.15,
            horizontal_spacing=0.1
        )

        # Add PCA plot
        pca_data = self.pca_results['embeddings']
        for category in ['L', 'H', 'N']:
            mask = self.df['Category'] == category
            indices = np.where(mask)[0]

            hover_text = [
                f"Category: {category_names[category]}<br>"
                f"Sentence: {self.df.iloc[i]['Sentence'][:100]}...<br>"
                f"Silhouette: {silhouette_scores['PCA']['per_sample'][i]:.4f}"
                for i in indices
            ]

            fig.add_trace(
                go.Scatter3d(
                    x=pca_data[mask, 0],
                    y=pca_data[mask, 1],
                    z=pca_data[mask, 2],
                    mode='markers+text',
                    marker=dict(size=8, color=color_map[category], opacity=0.8),
                    text=[str(i+1) for i in indices],
                    textposition='top center',
                    name=category_names[category],
                    hovertext=hover_text,
                    hoverinfo='text',
                    legendgroup=category,
                    showlegend=True
                ),
                row=1, col=1
            )

        # Add t-SNE plots
        for idx, (perplexity, result) in enumerate(self.tsne_results.items(), start=2):
            row = (idx - 1) // cols + 1
            col = (idx - 1) % cols + 1

            tsne_data = result['embeddings']
            method_key = f'tSNE_perplexity_{perplexity}'

            for category in ['L', 'H', 'N']:
                mask = self.df['Category'] == category
                indices = np.where(mask)[0]

                hover_text = [
                    f"Category: {category_names[category]}<br>"
                    f"Sentence: {self.df.iloc[i]['Sentence'][:100]}...<br>"
                    f"Silhouette: {silhouette_scores[method_key]['per_sample'][i]:.4f}"
                    for i in indices
                ]

                fig.add_trace(
                    go.Scatter3d(
                        x=tsne_data[mask, 0],
                        y=tsne_data[mask, 1],
                        z=tsne_data[mask, 2],
                        mode='markers+text',
                        marker=dict(size=8, color=color_map[category], opacity=0.8),
                        text=[str(i+1) for i in indices],
                        textposition='top center',
                        name=category_names[category],
                        hovertext=hover_text,
                        hoverinfo='text',
                        legendgroup=category,
                        showlegend=False
                    ),
                    row=row, col=col
                )

        # Update layout
        fig.update_layout(
            title_text="PCA vs t-SNE: 3D Embeddings Visualization<br><sub>Hover over points to see sentences</sub>",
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

    def generate_summary_report(self, silhouette_scores: Dict, best_sentences: Dict,
                               output_file: str = "analysis_summary.txt"):
        """Generate a comprehensive summary report"""
        print(f"\nGenerating summary report...")

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("PCA and t-SNE Analysis Summary Report\n")
            f.write("="*80 + "\n\n")

            # Dataset info
            f.write("DATASET INFORMATION\n")
            f.write("-"*80 + "\n")
            f.write(f"Total sentences: {len(self.df)}\n")
            f.write(f"Embedding model: {self.embedding_model}\n")
            f.write(f"Embedding dimensions: {self.embeddings.shape[1]}\n")
            f.write(f"Categories:\n")
            for cat, count in self.df['Category'].value_counts().items():
                f.write(f"  - {cat}: {count} sentences\n")
            f.write("\n")

            # PCA Results
            f.write("PCA ANALYSIS\n")
            f.write("-"*80 + "\n")
            f.write("Variance Explained:\n")
            for i, var in enumerate(self.pca_results['variance_explained']):
                f.write(f"  PC{i+1}: {var*100:.2f}%\n")
            f.write(f"  Cumulative: {self.pca_results['cumulative_variance'][-1]*100:.2f}%\n")
            f.write(f"\nSilhouette Score: {silhouette_scores['PCA']['overall']:.4f}\n")
            f.write("\n")

            # t-SNE Results
            f.write("t-SNE ANALYSIS\n")
            f.write("-"*80 + "\n")
            for perplexity in self.tsne_results.keys():
                method_key = f'tSNE_perplexity_{perplexity}'
                score = silhouette_scores[method_key]['overall']
                f.write(f"Perplexity {perplexity}: Silhouette Score = {score:.4f}\n")
            f.write("\n")

            # Comparison
            f.write("METHOD COMPARISON\n")
            f.write("-"*80 + "\n")
            all_scores = {k: v['overall'] for k, v in silhouette_scores.items()}
            best_method = max(all_scores, key=all_scores.get)
            f.write(f"Best performing method: {best_method} (score: {all_scores[best_method]:.4f})\n")
            f.write("\nAll scores:\n")
            for method, score in sorted(all_scores.items(), key=lambda x: x[1], reverse=True):
                f.write(f"  {method}: {score:.4f}\n")
            f.write("\n")

            # Best clustered sentences
            f.write("BEST CLUSTERED SENTENCES (Top 3 per category)\n")
            f.write("="*80 + "\n")

            for method, categories in best_sentences.items():
                f.write(f"\n{method}\n")
                f.write("-"*80 + "\n")

                for category, sentences in categories.items():
                    category_name = {'L': 'Love', 'H': 'Half-hearted', 'N': 'Neutral'}[category]
                    f.write(f"\n{category_name} ({category}):\n")
                    for idx, item in enumerate(sentences, 1):
                        f.write(f"  {idx}. [Score: {item[f'{method}_silhouette']:.4f}]\n")
                        f.write(f"     {item['Sentence']}\n")

        print(f"Saved summary report to: {output_file}")


def main():
    """Main execution function"""
    print("="*80)
    print("PCA and t-SNE Analysis of Sentence Embeddings")
    print("="*80)

    # Configuration
    API_KEY_FILE = "api_keys.txt"
    DATA_FILE = "DataSet.csv"
    PERPLEXITIES = [5, 15, 30]  # Different perplexity values to demonstrate impact

    # Load API key
    print("\nLoading API key...")
    with open(API_KEY_FILE, 'r') as f:
        for line in f:
            if line.startswith('OPENAI_API_KEY='):
                api_key = line.split('=', 1)[1].strip()
                break

    # Initialize analysis
    analysis = SentenceEmbeddingAnalysis(api_key=api_key, embedding_model="text-embedding-3-small")

    # Load data
    analysis.load_data(DATA_FILE)

    # Get embeddings (with caching)
    analysis.get_embeddings()

    # Apply PCA
    analysis.apply_pca(n_components=3)

    # Apply t-SNE with different perplexities
    analysis.apply_tsne(perplexities=PERPLEXITIES)

    # Calculate silhouette scores
    silhouette_scores = analysis.calculate_silhouette_scores()

    # Identify best clustered sentences
    best_sentences = analysis.identify_best_clustered(silhouette_scores, top_n=3)

    # Create 3D visualizations
    analysis.create_3d_visualization(silhouette_scores)

    # Generate summary report
    analysis.generate_summary_report(silhouette_scores, best_sentences)

    print("\n" + "="*80)
    print("Analysis Complete!")
    print("="*80)
    print("\nGenerated files:")
    print("  - embeddings_3d.html (Interactive 3D visualization)")
    print("  - analysis_summary.txt (Detailed summary report)")
    print("  - embeddings_cache.json (Cached embeddings for reuse)")
    print("\nOpen embeddings_3d.html in a browser to explore the interactive visualization!")


if __name__ == "__main__":
    main()
