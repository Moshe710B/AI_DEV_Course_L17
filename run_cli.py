"""
Command Line Interface
Simple CLI script to run analysis without GUI
"""

from embedding_service import EmbeddingService
from dimensionality_analysis import DimensionalityAnalyzer
from visualization import Visualizer


def main():
    """Main execution function"""
    print("="*80)
    print("PCA and t-SNE Analysis of Sentence Embeddings")
    print("="*80)

    # Configuration
    DATA_FILE = "DataSet.csv"
    PERPLEXITIES = [5, 10, 20]  # Must be < n_samples (30)

    # Load API key
    print("\nLoading API key...")
    api_key = EmbeddingService.load_api_key()

    # Initialize embedding service
    embedding_service = EmbeddingService(
        api_key=api_key,
        embedding_model="text-embedding-3-small"
    )

    # Load data
    df = embedding_service.load_data(DATA_FILE)

    # Get embeddings (with caching)
    embeddings = embedding_service.get_embeddings(
        sentences=df['Sentence'].tolist()
    )

    # Initialize analyzer
    analyzer = DimensionalityAnalyzer(embeddings, df)

    # Apply PCA
    analyzer.apply_pca(n_components=3)

    # Apply t-SNE with different perplexities
    analyzer.apply_tsne(perplexities=PERPLEXITIES)

    # Calculate silhouette scores
    silhouette_scores = analyzer.calculate_silhouette_scores()

    # Identify best clustered sentences
    best_sentences = analyzer.identify_best_clustered(silhouette_scores, top_n=3)

    # Create visualizations
    visualizer = Visualizer(df)
    visualizer.create_3d_visualization(
        pca_results=analyzer.pca_results,
        tsne_results=analyzer.tsne_results,
        silhouette_scores=silhouette_scores
    )

    # Generate summary report
    analyzer.generate_summary_report(silhouette_scores, best_sentences)

    print("\n" + "="*80)
    print("Analysis Complete!")
    print("="*80)
    print("\nGenerated files:")
    print("  - embeddings_3d.html (Interactive 3D visualization)")
    print("  - analysis_summary.txt (Detailed summary report)")
    print("  - embeddings_cache.json (Cached embeddings for reuse)")
    print("\nOpen embeddings_3d.html in a browser to explore the visualization!")


if __name__ == "__main__":
    main()
