# PCA and t-SNE Visualization of Sentence Embeddings

A comprehensive **modular Python application** demonstrating the impact of dimensionality reduction techniques on sentence embeddings using OpenAI's API, with interactive 3D visualizations and a **web GUI interface**.

**Version 2.0** - Now with modular architecture, real-time progress tracking, and optimized visualizations!

---

## Overview

This project analyzes 30 relationship-themed sentences using high-dimensional embeddings (1536 dimensions) and reduces them to 3D space using:
- **PCA (Principal Component Analysis)** - Linear dimensionality reduction
- **t-SNE (t-Distributed Stochastic Neighbor Embedding)** - Non-linear dimensionality reduction

The analysis demonstrates:
- How different reduction methods affect clustering
- The impact of t-SNE's perplexity parameter (5, 10, 20)
- Which sentences are best clustered within their categories (shows top 3 per category)
- Quality metrics using silhouette scores

### 🆕 What's New in Version 2.0:
- **Modular Architecture**: Split into 5 clean modules (each < 200 lines)
- **Web GUI**: Beautiful interface with real-time progress tracking
- **Optimized Visualization**: Shows only top 3 best-clustered sentences per category
- **Bug Fixes**: Fixed perplexity validation and scikit-learn compatibility issues
- **Enhanced UX**: Progress bars, status indicators, and interactive controls

---

## Dataset

**File**: `DataSet.csv`

30 sentences across 3 categories:

| Category | Description | Count |
|----------|-------------|-------|
| **L** (Love) | Committed, romantic expressions | 10 |
| **H** (Half-hearted) | Non-committal, avoidant statements | 10 |
| **N** (Neutral) | Ambiguous, unclear commitment level | 10 |

Example sentences:
- **L**: "You make every ordinary day feel like a beautiful adventure."
- **H**: "I'm just busy lately; you know how work gets, right."
- **N**: "You mean a lot to me, in your unique way."

---

## Features

### Core Functionality
- Generates embeddings using OpenAI's `text-embedding-3-small` model
- Applies PCA with variance analysis
- Applies t-SNE with multiple perplexity values (5, 10, 20) - **with validation**
- Calculates silhouette scores for clustering quality
- Identifies top 3 best-clustered sentences per category
- Creates interactive 3D visualizations showing **only top 3 per category** (9 points total)

### Smart Features
- **Embedding caching** - Saves API calls and costs on reruns
- **Multiple perplexity comparison** - Shows t-SNE parameter impact
- **Interactive plots** - Hover to see full sentences, scores, and rank
- **Comprehensive reporting** - Text summary with all metrics
- **Real-time progress** - Web GUI with live progress bar and status updates
- **Automatic validation** - Prevents invalid perplexity values

---

## Installation

### Prerequisites
- Python 3.8 or higher
- OpenAI API key

### Setup

1. **Clone or download this project**

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Configure API key**:

   Ensure `api_keys.txt` contains your OpenAI API key:
   ```
   OPENAI_API_KEY=sk-proj-your-key-here
   ```

4. **Verify dataset**:

   Ensure `DataSet.csv` is in the project directory.

---

## Modular Architecture

The application is organized into **5 separate Python files**, each focused on a specific responsibility:

| File | Lines | Purpose |
|------|-------|---------|
| **embedding_service.py** | 115 | OpenAI API integration and caching |
| **dimensionality_analysis.py** | 197 | PCA, t-SNE, and silhouette analysis |
| **visualization.py** | 207 | Interactive 3D Plotly visualizations |
| **app.py** | 157 | Flask web server with REST API |
| **run_cli.py** | 62 | Command-line interface |

### Why Modular?
- **Maintainability**: Each file has a single, clear purpose
- **Readability**: No file exceeds 200 lines of code
- **Testability**: Easy to unit test individual components
- **Reusability**: Import and use modules independently
- **Scalability**: Easy to extend or replace components

---

## Usage

### Option 1: Web GUI (Recommended)

Start the Flask web server:
```bash
python app.py
```

Then open your browser to: **http://localhost:5000**

**Features:**
- Click "Send Sentences to Embedding" button
- Watch real-time progress bar (0-100%)
- See current sentence being processed
- View results in browser or download

### Option 2: Command Line

Run the CLI script:
```bash
python run_cli.py
```

### What Happens

The application will:
1. Load 30 sentences from `DataSet.csv`
2. Generate embeddings via OpenAI API (or load from cache)
3. Apply PCA dimensionality reduction (3 components)
4. Apply t-SNE with perplexities: 5, 10, 20 (validated automatically)
5. Calculate silhouette scores for all methods
6. Identify top 3 best-clustered sentences per category
7. Create interactive 3D visualization (9 points total)
8. Generate comprehensive summary report

**Expected runtime**: 30-60 seconds (first run), ~5 seconds (cached)

### Console Output Example

```
================================================================================
PCA and t-SNE Analysis of Sentence Embeddings
================================================================================

Loading data from DataSet.csv...
Loaded 30 sentences
Categories: {'L': 10, 'H': 10, 'N': 10}

Generating embeddings using text-embedding-3-small...
  Processing 1/30: You make every ordinary day feel like a beautiful...
  ...
Generated embeddings with shape: (30, 1536)
Cached embeddings to embeddings_cache.json

Applying PCA with 3 components...
Variance explained by each component:
  PC1: 15.23%
  PC2: 8.45%
  PC3: 6.12%
Cumulative variance explained: 29.80%

Applying t-SNE with perplexities: [5, 15, 30]...
  Running t-SNE with perplexity=5...
  Running t-SNE with perplexity=15...
  Running t-SNE with perplexity=30...

Calculating silhouette scores...
  PCA Silhouette Score: 0.3421
  t-SNE (perplexity=5) Silhouette Score: 0.4156
  t-SNE (perplexity=15) Silhouette Score: 0.3892
  t-SNE (perplexity=30) Silhouette Score: 0.3645

Identifying top 3 best clustered sentences per category...

Creating 3D visualizations...
Saved interactive 3D visualization to: embeddings_3d.html

Generating summary report...
Saved summary report to: analysis_summary.txt

================================================================================
Analysis Complete!
================================================================================

Generated files:
  - embeddings_3d.html (Interactive 3D visualization)
  - analysis_summary.txt (Detailed summary report)
  - embeddings_cache.json (Cached embeddings for reuse)

Open embeddings_3d.html in a browser to explore the interactive visualization!
```

---

## Output Files

### 1. embeddings_3d.html

**Interactive 3D visualization** with side-by-side comparison:
- 1 PCA plot
- 3 t-SNE plots (perplexity 5, 10, 20)

**Features**:
- **Shows only top 3 sentences per category** (9 points total, not 30)
- Color-coded categories (Red=L, Blue=H, Green=N)
- Larger markers (size=10) for better visibility
- Numbered markers matching original sentence IDs
- Hover to see:
  - Full sentence text
  - Category name
  - Silhouette score
  - **Rank within category** (e.g., "#1 in Love")
- Interactive rotation and zoom
- Responsive layout

**How to use**:
1. Open in any modern web browser
2. Click and drag to rotate 3D plots
3. Scroll to zoom in/out
4. Hover over points to see details
5. Compare clustering across different methods

### 2. analysis_summary.txt

**Comprehensive text report** including:
- Dataset statistics
- Embedding model info
- PCA variance explained
- Silhouette scores for all methods
- Method performance comparison
- Top 3 best-clustered sentences per category (L, H, N) for each method

### 3. embeddings_cache.json

**Cached embeddings** for efficiency:
- Saves API calls on subsequent runs
- Reduces costs
- Speeds up experimentation
- Delete this file to regenerate embeddings

---

## Understanding the Results

### PCA (Principal Component Analysis)

**What it shows**: Linear relationships in the data

**Key metrics**:
- **Variance explained**: How much information is retained
  - Higher % = better representation in 3D
  - Typical range: 20-40% for 3 components

**When to use PCA**:
- Fast, deterministic results
- Good for understanding linear structure
- Interpretable components

### t-SNE (t-Distributed Stochastic Neighbor Embedding)

**What it shows**: Non-linear relationships and natural clusters

**Key parameter - Perplexity**:
- **Low (5)**: Emphasizes local structure, very tight clusters
- **Medium (15)**: Balanced view of local and global structure
- **High (30)**: Emphasizes global structure, broader perspective

**Characteristics**:
- Non-deterministic (varies slightly between runs)
- Better at revealing clusters than PCA
- Doesn't preserve distances between distant points

### Silhouette Score

**What it measures**: How well-separated clusters are

**Interpretation**:
- **0.7 - 1.0**: Strong, well-separated clusters
- **0.5 - 0.7**: Reasonable clustering
- **0.3 - 0.5**: Moderate clustering (typical for text)
- **< 0.3**: Weak or overlapping clusters

**Per-sample scores**:
- High score = sentence is well-clustered with its category
- Low score = sentence is ambiguous or misclassified

### Best Clustered Sentences

The top 3 sentences per category with highest silhouette scores:
- Most representative of their category
- Clearly distinct from other categories
- Good examples for understanding category differences

---

## Project Structure

```
L17 - PCA/
│
├── embedding_service.py          # OpenAI API & caching (115 lines)
├── dimensionality_analysis.py    # PCA & t-SNE analysis (197 lines)
├── visualization.py              # 3D Plotly plots (207 lines)
├── app.py                        # Flask web server (157 lines)
├── run_cli.py                    # CLI interface (62 lines)
│
├── templates/
│   └── index.html               # Web GUI interface
│
├── requirements.txt             # Python dependencies
├── api_keys.txt                 # OpenAI API key (not in git)
├── DataSet.csv                  # Input sentences (30 total)
│
├── PRD.md                       # Product Requirements Document (v2.0)
├── README.md                    # This file (updated)
├── USAGE.md                     # Detailed usage guide
│
└── [Generated outputs]
    ├── embeddings_3d.html       # Interactive visualization (top 3 per category)
    ├── analysis_summary.txt     # Text report with metrics
    └── embeddings_cache.json    # Cached embeddings (saves API calls)
```

---

## Technical Details

### Dependencies

| Package | Purpose | Version |
|---------|---------|---------|
| pandas | Data manipulation | ≥2.0.0 |
| numpy | Numerical operations | ≥1.24.0 |
| openai | OpenAI API client | ≥1.0.0 |
| plotly | Interactive 3D plots | ≥5.17.0 |
| scikit-learn | ML algorithms (PCA, t-SNE, metrics) | ≥1.3.0 |
| flask | Web framework for GUI | ≥3.0.0 |

### Embedding Model

**Model**: `text-embedding-3-small`
- **Dimensions**: 1536
- **Cost**: $0.02 / 1M tokens
- **For 30 sentences**: ~$0.001 (negligible)

**Why text-embedding-3-small?**
- Cost-effective for learning/experiments
- Fast generation
- High quality for English text
- Sufficient dimensions for analysis

### Algorithms

**PCA Configuration**:
```python
PCA(n_components=3)
```

**t-SNE Configuration**:
```python
TSNE(
    n_components=3,
    perplexity=[5, 10, 20],  # Validated to be < n_samples
    max_iter=1000,            # Updated from n_iter
    random_state=42
)
```

---

## Use Cases

### Educational
- Learn dimensionality reduction techniques
- Understand PCA vs t-SNE differences
- Explore perplexity impact on clustering
- Practice embedding analysis

### Research
- Analyze semantic similarity in text
- Evaluate category separation
- Identify ambiguous or misclassified examples
- Compare embedding quality

### Development
- Validate custom embeddings
- Debug clustering issues
- Visualize high-dimensional data
- Quality check text classifications

---

## Cost Estimation

**OpenAI API Costs** (text-embedding-3-small):
- **30 sentences** ≈ 500 tokens
- **Cost**: $0.02 / 1M tokens
- **Total**: ~$0.001 per run

**With caching**:
- First run: $0.001
- Subsequent runs: $0.00 (uses cache)

**Budget-friendly for experiments and learning!**

---

## Learning Outcomes

After running this project, you will understand:

1. How to use OpenAI embeddings API
2. Differences between PCA and t-SNE
3. Impact of perplexity on t-SNE clustering
4. How to measure clustering quality (silhouette scores)
5. Interpreting 3D visualizations of high-dimensional data
6. Best practices for caching expensive API calls
7. Creating interactive visualizations with Plotly

---

## Further Reading

### Dimensionality Reduction
- [Visualizing Data using t-SNE](https://www.jmlr.org/papers/volume9/vandermaaten08a/vandermaaten08a.pdf) - Original paper
- [How to Use t-SNE Effectively](https://distill.pub/2016/misread-tsne/) - Interactive guide
- [PCA Explained Visually](https://setosa.io/ev/principal-component-analysis/)

### OpenAI Embeddings
- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)
- [Best Practices for Embeddings](https://platform.openai.com/docs/guides/embeddings/use-cases)

### Clustering Metrics
- [Silhouette Analysis](https://scikit-learn.org/stable/auto_examples/cluster/plot_kmeans_silhouette_analysis.html)

---

## Contributing

This is an educational project. Feel free to:
- Experiment with different parameters
- Try different embedding models
- Add new visualization types
- Extend to larger datasets

---

## License

Educational project - Free to use and modify.

---

## FAQ

**Q: Why are embeddings 1536 dimensions?**
A: This is the output size of OpenAI's text-embedding-3-small model. Higher dimensions capture more information.

**Q: Can I use this with my own sentences?**
A: Yes! Just replace `DataSet.csv` with your sentences. Keep the format: `Category,Sentence`

**Q: Which method is better - PCA or t-SNE?**
A: Depends on your goal:
- PCA: Fast, interpretable, preserves global structure
- t-SNE: Better clustering, reveals non-linear relationships

**Q: Why do I get different t-SNE results each time?**
A: t-SNE is stochastic. Set `random_state=42` for reproducibility (already configured).

**Q: Can I visualize in 2D instead of 3D?**
A: Yes! Change `n_components=2` in both PCA and t-SNE calls, and modify visualization code.

**Q: What if my categories don't separate well?**
A: This means:
- Categories are semantically similar
- Need more data
- Consider different embedding model
- Try different reduction parameters

**Q: How do I interpret low silhouette scores?**
A: Scores < 0.3 indicate weak clustering. This is common in text data where categories overlap semantically.

---

## Acknowledgments

- OpenAI for embeddings API
- scikit-learn for ML algorithms
- Plotly for interactive visualizations
- AI DEV Course - Lesson 17 (PCA)

---

## Contact & Support

For questions about this project:
1. Check the troubleshooting section
2. Review the PRD.md for technical details
3. Consult the inline code comments

---

**Happy Visualizing!**

Explore the fascinating world of dimensionality reduction and see how different algorithms reveal hidden patterns in high-dimensional text embeddings.
