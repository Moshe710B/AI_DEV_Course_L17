# Usage Guide

## Restructured Application

The application has been split into multiple modules for better organization and maintainability.

## File Structure

```
L17 - PCA/
│
├── embedding_service.py          # Handles OpenAI API and caching (115 lines)
├── dimensionality_analysis.py    # PCA and t-SNE analysis (197 lines)
├── visualization.py              # 3D Plotly visualizations (155 lines)
├── app.py                        # Flask web interface (157 lines)
├── run_cli.py                    # Command-line interface (62 lines)
│
├── templates/
│   └── index.html               # Web GUI interface
│
├── requirements.txt             # Python dependencies
├── api_keys.txt                 # OpenAI API key
├── DataSet.csv                  # Input sentences
│
└── [Generated outputs]
    ├── embeddings_3d.html       # Interactive visualization
    ├── analysis_summary.txt     # Text report
    └── embeddings_cache.json    # Cached embeddings
```

## Bug Fixes

### Fixed t-SNE Error
- **Error**: `TypeError: TSNE.__init__() got an unexpected keyword argument 'n_iter'`
- **Fix**: Changed `n_iter=1000` to `max_iter=1000` (newer scikit-learn version compatibility)
- **Location**: [dimensionality_analysis.py:69](dimensionality_analysis.py#L69)

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure API key is configured in `api_keys.txt`

## Running the Application

### Option 1: Web GUI (Recommended)

Start the Flask server:
```bash
python app.py
```

Then open your browser to: **http://localhost:5000**

**Features:**
- Interactive web interface
- Real-time progress tracking
- Progress bar showing embedding generation
- Current sentence being processed
- Button to send sentences to embedding
- View visualization directly in browser
- Download results

### Option 2: Command Line

Run the CLI script:
```bash
python run_cli.py
```

This runs the complete analysis and generates all output files.

## Web GUI Usage

1. **Start Server**: Run `python app.py`
2. **Open Browser**: Navigate to http://localhost:5000
3. **Click Button**: "Send Sentences to Embedding"
4. **Watch Progress**:
   - See progress bar updating
   - Current sentence being processed
   - Analysis phase indicator
5. **View Results**:
   - Click "View 3D Visualization" to open in new tab
   - Click "Download Visualization" to save HTML file
   - Click "Download Summary Report" to save text report

## Module Descriptions

### embedding_service.py (115 lines)
- Loads sentences from CSV
- Generates OpenAI embeddings
- Handles caching to avoid repeated API calls
- Progress callback support for GUI

**Key Classes:**
- `EmbeddingService`: Main service class

### dimensionality_analysis.py (197 lines)
- Applies PCA dimensionality reduction
- Applies t-SNE with multiple perplexities
- Calculates silhouette scores
- Identifies best-clustered sentences
- Generates summary reports

**Key Classes:**
- `DimensionalityAnalyzer`: Main analyzer class

### visualization.py (155 lines)
- Creates 3D Plotly visualizations
- Side-by-side comparison of PCA and t-SNE
- Interactive hover information
- Color-coded by category

**Key Classes:**
- `Visualizer`: Main visualization class

### app.py (157 lines)
- Flask web server
- REST API endpoints
- Background threading for long-running analysis
- Progress tracking
- File download endpoints

**Key Routes:**
- `/` - Main page
- `/start_analysis` - Start analysis (POST)
- `/status` - Get current status (polling)
- `/view_visualization` - View 3D plot
- `/download/<filename>` - Download files

### run_cli.py (62 lines)
- Simple command-line interface
- Runs complete analysis pipeline
- No GUI dependencies

## API Endpoints

### POST /start_analysis
Start the analysis process in background thread

**Response:**
```json
{
    "status": "started"
}
```

### GET /status
Get current analysis status (poll this endpoint)

**Response:**
```json
{
    "status": "embedding",  // or "analyzing", "complete", "error"
    "progress": 15,
    "total": 30,
    "current_sentence": "You make every ordinary day...",
    "message": "Generating embeddings...",
    "error": null
}
```

### GET /view_visualization
Open the 3D visualization directly in browser

### GET /download/<filename>
Download generated files:
- `embeddings_3d.html`
- `analysis_summary.txt`

## Progress Tracking

The web GUI shows real-time progress:

1. **Embedding Phase**:
   - Progress bar shows X/30 sentences
   - Displays current sentence being processed
   - Updates every 500ms

2. **Analysis Phase**:
   - Shows current step (PCA, t-SNE, visualization)
   - Spinner animation
   - Status messages

3. **Complete**:
   - Shows success message
   - Enables result buttons
   - Re-enables start button

## Error Handling

The application handles common errors:

- **Missing API key**: Clear error message
- **Invalid CSV**: Validation and error reporting
- **API failures**: Retry logic and error display
- **File not found**: Graceful error messages

## Performance

- **First run**: ~30-60 seconds (API calls)
- **Subsequent runs**: ~5 seconds (cached embeddings)
- **Memory usage**: ~200MB for 30 sentences

## Troubleshooting

### Port Already in Use
If port 5000 is already in use, modify `app.py`:
```python
app.run(debug=True, use_reloader=False, port=5001)
```

### Module Import Errors
Ensure you're in the correct directory:
```bash
cd "c:\Users\user\Desktop\Moshe H2 2024\AI DEV Course\L17 - PCA"
```

### Flask Not Running
Install Flask:
```bash
pip install flask
```

### Browser Not Opening
Manually navigate to: http://localhost:5000

## Development Notes

Each module is designed to be:
- **Independent**: Can be imported and used separately
- **Under 200 lines**: Easy to read and maintain
- **Well-documented**: Clear docstrings and comments
- **Testable**: Clean interfaces for unit testing

## Example Usage in Code

```python
from embedding_service import EmbeddingService
from dimensionality_analysis import DimensionalityAnalyzer
from visualization import Visualizer

# Load API key
api_key = EmbeddingService.load_api_key()

# Create service
service = EmbeddingService(api_key)

# Load data
df = service.load_data("DataSet.csv")

# Get embeddings
embeddings = service.get_embeddings(df['Sentence'].tolist())

# Analyze
analyzer = DimensionalityAnalyzer(embeddings, df)
analyzer.apply_pca(n_components=3)
analyzer.apply_tsne(perplexities=[5, 15, 30])
scores = analyzer.calculate_silhouette_scores()

# Visualize
viz = Visualizer(df)
viz.create_3d_visualization(
    analyzer.pca_results,
    analyzer.tsne_results,
    scores
)
```

## Next Steps

1. Run the web GUI to see the interactive interface
2. Click "Send Sentences to Embedding" to start analysis
3. Watch the progress bar as embeddings are generated
4. View the 3D visualization when complete
5. Download the summary report for detailed metrics

Enjoy exploring dimensionality reduction!
