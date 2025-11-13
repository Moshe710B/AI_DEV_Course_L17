"""
Flask Web Application
Provides GUI interface for PCA and t-SNE analysis
"""

from flask import Flask, render_template, jsonify, send_file, request
import os
import threading
from embedding_service import EmbeddingService
from dimensionality_analysis import DimensionalityAnalyzer
from visualization import Visualizer

app = Flask(__name__)

# Global state
analysis_state = {
    'status': 'idle',  # idle, embedding, analyzing, complete, error
    'progress': 0,
    'total': 0,
    'current_sentence': '',
    'message': '',
    'error': None
}


def progress_callback(current, total, sentence):
    """Update progress during embedding generation"""
    analysis_state['progress'] = current
    analysis_state['total'] = total
    analysis_state['current_sentence'] = sentence[:50] + '...'


def run_analysis():
    """Run the complete analysis pipeline"""
    global analysis_state

    try:
        analysis_state['status'] = 'embedding'
        analysis_state['message'] = 'Initializing...'

        # Configuration
        DATA_FILE = "DataSet.csv"
        PERPLEXITIES = [5, 10, 20]  # Must be < n_samples (30)

        # Load API key
        analysis_state['message'] = 'Loading API key...'
        api_key = EmbeddingService.load_api_key()

        # Initialize embedding service
        embedding_service = EmbeddingService(
            api_key=api_key,
            embedding_model="text-embedding-3-small"
        )

        # Load data
        analysis_state['message'] = 'Loading sentences...'
        df = embedding_service.load_data(DATA_FILE)

        # Generate embeddings
        analysis_state['message'] = 'Generating embeddings...'
        embeddings = embedding_service.get_embeddings(
            sentences=df['Sentence'].tolist(),
            progress_callback=progress_callback
        )

        # Start analysis phase
        analysis_state['status'] = 'analyzing'
        analysis_state['message'] = 'Running PCA analysis...'

        # Initialize analyzer
        analyzer = DimensionalityAnalyzer(embeddings, df)

        # Apply PCA
        analyzer.apply_pca(n_components=3)

        # Apply t-SNE
        analysis_state['message'] = 'Running t-SNE analysis...'
        analyzer.apply_tsne(perplexities=PERPLEXITIES)

        # Calculate silhouette scores
        analysis_state['message'] = 'Calculating silhouette scores...'
        silhouette_scores = analyzer.calculate_silhouette_scores()

        # Identify best clustered sentences
        analysis_state['message'] = 'Identifying best clustered sentences...'
        best_sentences = analyzer.identify_best_clustered(silhouette_scores, top_n=3)

        # Create visualizations
        analysis_state['message'] = 'Creating 3D visualizations...'
        visualizer = Visualizer(df)
        visualizer.create_3d_visualization(
            pca_results=analyzer.pca_results,
            tsne_results=analyzer.tsne_results,
            silhouette_scores=silhouette_scores
        )

        # Generate summary report
        analysis_state['message'] = 'Generating summary report...'
        analyzer.generate_summary_report(silhouette_scores, best_sentences)

        # Complete
        analysis_state['status'] = 'complete'
        analysis_state['message'] = 'Analysis complete!'
        analysis_state['progress'] = 100

    except Exception as e:
        analysis_state['status'] = 'error'
        analysis_state['error'] = str(e)
        analysis_state['message'] = f'Error: {str(e)}'
        print(f"Error during analysis: {e}")
        import traceback
        traceback.print_exc()


@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')


@app.route('/start_analysis', methods=['POST'])
def start_analysis():
    """Start the analysis in a background thread"""
    global analysis_state

    if analysis_state['status'] in ['embedding', 'analyzing']:
        return jsonify({'error': 'Analysis already running'}), 400

    # Reset state
    analysis_state = {
        'status': 'idle',
        'progress': 0,
        'total': 0,
        'current_sentence': '',
        'message': 'Starting analysis...',
        'error': None
    }

    # Start analysis in background thread
    thread = threading.Thread(target=run_analysis)
    thread.daemon = True
    thread.start()

    return jsonify({'status': 'started'})


@app.route('/status')
def get_status():
    """Get current analysis status"""
    return jsonify(analysis_state)


@app.route('/download/<filename>')
def download_file(filename):
    """Download generated files"""
    allowed_files = ['embeddings_3d.html', 'analysis_summary.txt']

    if filename not in allowed_files:
        return jsonify({'error': 'File not allowed'}), 403

    if not os.path.exists(filename):
        return jsonify({'error': 'File not found'}), 404

    return send_file(filename, as_attachment=True)


@app.route('/view_visualization')
def view_visualization():
    """View the 3D visualization directly"""
    viz_file = 'embeddings_3d.html'

    if not os.path.exists(viz_file):
        return "Visualization not yet generated. Please run the analysis first.", 404

    return send_file(viz_file)


if __name__ == '__main__':
    print("="*80)
    print("PCA and t-SNE Analysis Web Interface")
    print("="*80)
    print("\nStarting server...")
    print("Open your browser and navigate to: http://localhost:5000")
    print("\nPress Ctrl+C to stop the server")
    print("="*80)

    app.run(debug=True, use_reloader=False)
