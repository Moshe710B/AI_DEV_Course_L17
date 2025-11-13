"""
Dimensionality Reduction Analysis Module
Handles PCA and t-SNE analysis with metrics
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, silhouette_samples
from typing import Dict, List, Tuple


class DimensionalityAnalyzer:
    """Analyzer for PCA and t-SNE dimensionality reduction"""

    def __init__(self, embeddings: np.ndarray, df: pd.DataFrame):
        """
        Initialize analyzer

        Args:
            embeddings: High-dimensional embeddings array
            df: DataFrame with sentence data
        """
        self.embeddings = embeddings
        self.df = df
        self.pca_results = None
        self.tsne_results = {}

    def apply_pca(self, n_components: int = 3) -> Tuple[np.ndarray, Dict]:
        """
        Apply PCA dimensionality reduction

        Args:
            n_components: Number of components to extract

        Returns:
            Tuple of (reduced embeddings, results dict)
        """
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

        return pca_embeddings, self.pca_results

    def apply_tsne(self, perplexities: List[int] = [5, 10, 20]) -> Dict:
        """
        Apply t-SNE with different perplexity values

        Args:
            perplexities: List of perplexity values to test

        Returns:
            Dictionary of results for each perplexity
        """
        # Validate perplexities against sample size
        n_samples = len(self.embeddings)
        valid_perplexities = [p for p in perplexities if p < n_samples]

        if len(valid_perplexities) < len(perplexities):
            invalid = [p for p in perplexities if p >= n_samples]
            print(f"WARNING: Perplexity values {invalid} are >= n_samples ({n_samples})")
            print(f"Using valid perplexities: {valid_perplexities}")

        if not valid_perplexities:
            raise ValueError(f"No valid perplexities! All values must be < {n_samples}")

        print(f"\nApplying t-SNE with perplexities: {valid_perplexities}...")

        for perplexity in valid_perplexities:
            print(f"  Running t-SNE with perplexity={perplexity}...")
            tsne = TSNE(
                n_components=3,
                perplexity=perplexity,
                random_state=42,
                max_iter=1000,  # Fixed: changed from n_iter to max_iter
                verbose=0
            )
            tsne_embeddings = tsne.fit_transform(self.embeddings)

            self.tsne_results[perplexity] = {
                'embeddings': tsne_embeddings,
                'model': tsne
            }

        return self.tsne_results

    def calculate_silhouette_scores(self) -> Dict:
        """
        Calculate silhouette scores for PCA and t-SNE results

        Returns:
            Dictionary of scores for each method
        """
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

    def identify_best_clustered(
        self,
        silhouette_scores: Dict,
        top_n: int = 3
    ) -> Dict:
        """
        Identify best clustered sentences for each category

        Args:
            silhouette_scores: Dictionary of silhouette scores
            top_n: Number of top sentences to identify per category

        Returns:
            Dictionary of best sentences per method and category
        """
        print(f"\nIdentifying top {top_n} best clustered sentences per category...")

        best_sentences = {}

        for method, scores in silhouette_scores.items():
            per_sample_scores = scores['per_sample']
            self.df[f'{method}_silhouette'] = per_sample_scores

            method_best = {}
            for category in ['L', 'H', 'N']:
                category_df = self.df[self.df['Category'] == category].copy()
                category_df = category_df.nlargest(top_n, f'{method}_silhouette')

                method_best[category] = category_df[
                    ['Sentence', f'{method}_silhouette']
                ].to_dict('records')

                print(f"\n  {method} - Category {category} (top {top_n}):")
                for idx, row in enumerate(category_df.itertuples(), 1):
                    sentence = getattr(row, 'Sentence')
                    score = getattr(row, f'{method}_silhouette')
                    print(f"    {idx}. [{score:.4f}] {sentence[:60]}...")

            best_sentences[method] = method_best

        return best_sentences

    def generate_summary_report(
        self,
        silhouette_scores: Dict,
        best_sentences: Dict,
        output_file: str = "analysis_summary.txt"
    ):
        """
        Generate comprehensive summary report

        Args:
            silhouette_scores: Silhouette scores dictionary
            best_sentences: Best sentences dictionary
            output_file: Output file path
        """
        print(f"\nGenerating summary report...")

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("PCA and t-SNE Analysis Summary Report\n")
            f.write("="*80 + "\n\n")

            # Dataset info
            f.write("DATASET INFORMATION\n")
            f.write("-"*80 + "\n")
            f.write(f"Total sentences: {len(self.df)}\n")
            f.write(f"Embedding dimensions: {self.embeddings.shape[1]}\n")
            f.write(f"Categories:\n")
            for cat, count in self.df['Category'].value_counts().items():
                f.write(f"  - {cat}: {count} sentences\n")
            f.write("\n")

            # PCA Results
            if self.pca_results:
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
