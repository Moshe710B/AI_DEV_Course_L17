# Product Requirements Document (PRD)
## PCA and t-SNE Visualization of Sentence Embeddings

---

## Document Information
- **Version**: 2.0
- **Date**: 2025-11-13
- **Project**: Dimensionality Reduction Analysis for Sentence Embeddings
- **Status**: Implementation Complete - Modular Architecture
- **Last Updated**: Fixed perplexity validation, modular structure, web GUI added

---

## 1. Executive Summary

This project demonstrates the impact of dimensionality reduction techniques (PCA and t-SNE) on high-dimensional sentence embeddings. By analyzing 30 relationship-themed sentences across three categories, we visualize how different algorithms and parameters affect clustering and separation in 3D space.

### Key Objectives
- Generate embeddings for 30 sentences using OpenAI's text-embedding-3-small model
- Apply PCA and t-SNE dimensionality reduction techniques
- Demonstrate the impact of t-SNE perplexity parameter on clustering
- Identify best-clustered sentences using silhouette analysis
- Create interactive 3D visualizations showing **only top 3 sentences per category**
- Provide both **web GUI** and **command-line** interfaces
- Implement **modular architecture** with separate files for maintainability

---

## 2. Problem Statement

High-dimensional embeddings (1536 dimensions) are difficult to visualize and understand. Data scientists and ML practitioners need effective ways to:
- Visualize embedding spaces in 2D/3D
- Understand clustering quality and category separation
- Compare linear (PCA) vs non-linear (t-SNE) reduction methods
- Evaluate the impact of hyperparameters (perplexity) on results

---

## 3. Target Users

- **Primary**: AI/ML students learning dimensionality reduction
- **Secondary**: Data scientists evaluating embedding quality
- **Tertiary**: Researchers studying semantic similarity in text

---

## 4. Dataset Specification

### 4.1 Data Source
- **File**: `DataSet.csv`
- **Total Sentences**: 30
- **Format**: CSV with columns `Category` and `Sentence`

### 4.2 Category Distribution
| Category | Description | Count | Example |
|----------|-------------|-------|---------|
| L (Love) | Committed, romantic expressions | 10 | "You make every ordinary day feel like a beautiful adventure." |
| H (Half-hearted) | Non-committal, avoidant statements | 10 | "I'm just busy lately; you know how work gets, right." |
| N (Neutral) | Ambiguous, unclear commitment level | 10 | "You mean a lot to me, in your unique way." |

---

## 5. Technical Requirements

### 5.1 Embedding Generation
- **Model**: OpenAI `text-embedding-3-small`
- **Dimensions**: 1536
- **API**: OpenAI Embeddings API
- **Caching**: Local JSON cache to reduce API calls

### 5.2 Dimensionality Reduction

#### PCA (Principal Component Analysis)
- **Components**: 3 (for 3D visualization)
- **Output Metrics**:
  - Variance explained per component
  - Cumulative variance explained
  - Silhouette score for clustering quality

#### t-SNE (t-Distributed Stochastic Neighbor Embedding)
- **Components**: 3 (for 3D visualization)
- **Perplexity Values**: [5, 10, 20] (must be < n_samples)
  - **Perplexity 5**: Emphasizes local structure, tighter clusters
  - **Perplexity 10**: Balanced view
  - **Perplexity 20**: More global structure, broader perspective
- **Max Iterations**: 1000 (updated from deprecated `n_iter`)
- **Random State**: 42 (for reproducibility)
- **Validation**: Automatic filtering of invalid perplexity values

### 5.3 Clustering Analysis
- **Metric**: Silhouette Score
  - Overall score per method
  - Per-sample scores for ranking
- **Best Sentences**: Top 3 per category with highest silhouette scores

---

## 6. Functional Requirements

### 6.1 Core Features

| Feature ID | Feature | Priority | Status |
|------------|---------|----------|--------|
| F1 | Load sentences from CSV | MUST | ✓ |
| F2 | Generate OpenAI embeddings with caching | MUST | ✓ |
| F3 | Apply PCA with variance analysis | MUST | ✓ |
| F4 | Apply t-SNE with multiple perplexities | MUST | ✓ |
| F5 | Calculate silhouette scores | MUST | ✓ |
| F6 | Identify top 3 best clustered per category | MUST | ✓ |
| F7 | Create interactive 3D visualizations | MUST | ✓ |
| F8 | Generate summary report | MUST | ✓ |

### 6.2 Visualization Requirements

#### 3D Interactive Plots
- **Library**: Plotly
- **Layout**: Side-by-side comparison (1 PCA + 3 t-SNE variants)
- **Display**: Shows **only top 3 sentences per category** (9 points total)
- **Features**:
  - Color-coded by category (Red=L, Blue=H, Green=N)
  - Numbered markers matching original sentence IDs
  - Larger markers (size=10) for better visibility
  - Hover information:
    - Full sentence text
    - Category name
    - Silhouette score
    - **Rank within category** (e.g., "#1 in Love")
  - Interactive rotation and zoom
  - Legend for categories

#### Export Format
- HTML file with embedded JavaScript
- Fully interactive in any modern browser
- No external dependencies required

---

## 7. Output Deliverables

### 7.1 Generated Files

| File | Description | Format |
|------|-------------|--------|
| `embeddings_3d.html` | Interactive 3D visualizations | HTML + Plotly.js |
| `analysis_summary.txt` | Detailed text report with metrics | TXT (UTF-8) |
| `embeddings_cache.json` | Cached embeddings for reuse | JSON |

### 7.2 Report Contents

The `analysis_summary.txt` includes:
1. **Dataset Information**
   - Total sentences and distribution
   - Embedding model and dimensions
2. **PCA Analysis**
   - Variance explained per component
   - Cumulative variance
   - Silhouette score
3. **t-SNE Analysis**
   - Silhouette scores for each perplexity
4. **Method Comparison**
   - Best performing method
   - Ranked scores
5. **Best Clustered Sentences**
   - Top 3 per category for each method
   - With silhouette scores

---

## 8. Performance Metrics

### 8.1 Success Criteria

| Metric | Target | Measurement |
|--------|--------|-------------|
| Embedding Generation | < 30 seconds for all 30 sentences | API call time |
| Silhouette Score | > 0.3 for at least one method | Sklearn silhouette_score |
| Visualization Load Time | < 5 seconds | HTML file size < 5MB |
| Category Separation | Visible clustering in 3D space | Visual inspection |

### 8.2 Evaluation Metrics

1. **Silhouette Score**
   - Range: [-1, 1]
   - Higher is better
   - > 0.5: Strong clustering
   - 0.3-0.5: Moderate clustering
   - < 0.3: Weak clustering

2. **Variance Explained (PCA only)**
   - Target: > 20% cumulative variance in 3 components
   - Indicates information retention

---

## 9. Technical Stack

| Component | Technology | Version |
|-----------|------------|---------|
| Language | Python | 3.8+ |
| Embeddings | OpenAI API | >= 1.0.0 |
| Data Processing | pandas, numpy | Latest |
| Dimensionality Reduction | scikit-learn | >= 1.3.0 |
| Visualization | Plotly | >= 5.17.0 |
| Web Framework | Flask | >= 3.0.0 |

## 9.1 Modular Architecture

The application is split into **5 separate Python files**, each under 200 lines of code for maintainability:

| File | Lines | Purpose | Key Responsibilities |
|------|-------|---------|---------------------|
| **embedding_service.py** | 115 | API & Caching | • OpenAI API integration<br>• Embedding generation<br>• Local JSON caching<br>• Progress callbacks |
| **dimensionality_analysis.py** | 197 | Analysis Engine | • PCA implementation<br>• t-SNE with validation<br>• Silhouette scoring<br>• Best sentence identification<br>• Report generation |
| **visualization.py** | 207 | 3D Plotting | • Interactive Plotly visualizations<br>• Top-N filtering per category<br>• Side-by-side comparisons<br>• Hover information |
| **app.py** | 157 | Web Interface | • Flask web server<br>• REST API endpoints<br>• Background threading<br>• Real-time progress tracking |
| **run_cli.py** | 62 | CLI Interface | • Command-line execution<br>• Simple orchestration<br>• Console output |

### Benefits of Modular Design:
- **Maintainability**: Each module has a single responsibility
- **Testability**: Easy to unit test individual components
- **Readability**: No file exceeds 200 lines
- **Reusability**: Modules can be imported independently
- **Scalability**: Easy to extend or replace components

---

## 10. Configuration

### 10.1 API Key Management
- **File**: `api_keys.txt`
- **Format**: `OPENAI_API_KEY=sk-...`
- **Security**: NOT committed to version control

### 10.2 Hyperparameters

```python
EMBEDDING_MODEL = "text-embedding-3-small"
PCA_COMPONENTS = 3
TSNE_COMPONENTS = 3
TSNE_PERPLEXITIES = [5, 10, 20]  # Must be < n_samples (30)
TSNE_MAX_ITERATIONS = 1000  # Changed from n_iter to max_iter
TOP_N_SENTENCES = 3  # Per category (shown in visualization)
```

---

## 11. User Workflow

### 11.1 Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Ensure `api_keys.txt` contains valid OpenAI API key
3. Verify `DataSet.csv` is in the same directory

### 11.2 Execution Options

#### Option A: Web GUI (Recommended)
1. Run: `python app.py`
2. Open browser to `http://localhost:5000`
3. Click **"Send Sentences to Embedding"** button
4. Watch real-time progress:
   - Progress bar (0-100%)
   - Current sentence being processed
   - Analysis phase indicators
5. View results:
   - Click "View 3D Visualization" to open in new tab
   - Download HTML visualization
   - Download summary report

#### Option B: Command Line
1. Run: `python run_cli.py`
2. Monitor console output for progress
3. Wait for completion (30-60 seconds)
4. Files generated automatically

### 11.3 Analysis
1. Open `embeddings_3d.html` in browser
2. Explore 3D plots showing **top 3 sentences per category**:
   - Rotate views with mouse
   - Zoom in/out
   - Hover over points to see:
     - Full sentence text
     - Silhouette score
     - Rank within category
3. Review `analysis_summary.txt` for detailed metrics

---

## 12. Expected Insights

### 12.1 PCA Insights
- How much variance is captured in first 3 components
- Linear relationships between sentence categories
- Whether linear projection separates categories

### 12.2 t-SNE Insights
- **Perplexity Impact**:
  - Low perplexity (5): Very tight, local clusters
  - Medium perplexity (15): Balanced view
  - High perplexity (30): Global structure emphasis
- Non-linear relationships and natural clustering
- Which perplexity best separates the three categories

### 12.3 Best Clustered Sentences
- Which sentences are most representative of their category
- Outliers that don't fit their assigned category well
- Potential misclassifications or ambiguous cases

---

## 13. Limitations & Constraints

### 13.1 Known Limitations
- Small dataset (30 sentences) - results may not generalize
- t-SNE is stochastic - different runs may vary slightly
- 3D reduction loses most information (1536 → 3 dimensions)
- Silhouette score assumes spherical clusters

### 13.2 Resource Requirements
- Internet connection for OpenAI API
- Modern browser for HTML visualization
- ~5MB disk space for outputs

---

## 14. Future Enhancements

### Potential Additions (Out of Scope for v1.0)
- [ ] 2D visualizations for comparison
- [ ] UMAP as alternative reduction method
- [ ] Cluster validation indices (Davies-Bouldin, Calinski-Harabasz)
- [ ] Animated plots showing perplexity transition
- [ ] Batch processing for multiple datasets
- [ ] Web-based UI for parameter tuning
- [ ] Comparison with other embedding models (text-embedding-3-large, etc.)

---

## 15. Acceptance Criteria

### Definition of Done
- [x] Script runs without errors on sample dataset
- [x] All 30 sentences are processed and embedded
- [x] PCA produces variance explained metrics
- [x] t-SNE runs with 3 different perplexities (with validation)
- [x] Silhouette scores calculated for all methods
- [x] Top 3 sentences identified per category
- [x] Interactive 3D HTML visualization generated (showing only top 3 per category)
- [x] Text summary report generated
- [x] Embeddings cached for reuse
- [x] Documentation (README.md, USAGE.md) provided
- [x] **Modular architecture implemented** (5 separate files, each < 200 lines)
- [x] **Web GUI with progress tracking** implemented
- [x] **Bug fixes applied** (perplexity validation, max_iter parameter)

---

## 16. Glossary

| Term | Definition |
|------|------------|
| **Embedding** | Dense vector representation of text in high-dimensional space |
| **PCA** | Principal Component Analysis - linear dimensionality reduction |
| **t-SNE** | t-Distributed Stochastic Neighbor Embedding - non-linear reduction |
| **Perplexity** | t-SNE parameter balancing local vs global structure (roughly = # neighbors) |
| **Silhouette Score** | Metric measuring how similar an object is to its cluster vs other clusters |
| **Variance Explained** | Proportion of dataset variance retained after PCA reduction |

---

## 17. References

- OpenAI Embeddings API: https://platform.openai.com/docs/guides/embeddings
- scikit-learn PCA: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html
- scikit-learn t-SNE: https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html
- Silhouette Analysis: https://scikit-learn.org/stable/modules/clustering.html#silhouette-coefficient
- Plotly 3D Scatter: https://plotly.com/python/3d-scatter-plots/
- Flask Documentation: https://flask.palletsprojects.com/

---

## 18. Version History & Bug Fixes

### Version 2.0 (2025-11-13) - Major Update

#### Bug Fixes:
1. **t-SNE Parameter Error**
   - **Issue**: `TypeError: TSNE.__init__() got an unexpected keyword argument 'n_iter'`
   - **Fix**: Changed `n_iter=1000` to `max_iter=1000` for scikit-learn compatibility
   - **Location**: `dimensionality_analysis.py:89`

2. **Perplexity Validation Error**
   - **Issue**: `ValueError: perplexity (30) must be less than n_samples (30)`
   - **Fix**: Changed perplexity values from [5, 15, 30] to [5, 10, 20]
   - **Added**: Automatic validation to filter invalid perplexity values
   - **Location**: `dimensionality_analysis.py:72-82`

#### New Features:
1. **Modular Architecture**
   - Split monolithic 433-line file into 5 modules
   - Each file under 200 lines for better maintainability
   - Clear separation of concerns

2. **Web GUI Interface**
   - Flask-based web application
   - Real-time progress tracking with progress bar
   - Shows current sentence being processed
   - Interactive buttons for viewing and downloading results

3. **Optimized Visualization**
   - Now shows only top 3 sentences per category (9 total points)
   - Larger markers for better visibility
   - Added rank information in hover text
   - Cleaner, more focused visualizations

4. **Enhanced Documentation**
   - Added USAGE.md with detailed instructions
   - Updated README.md with modular architecture explanation
   - Comprehensive API endpoint documentation

### Version 1.0 (2025-11-11) - Initial Release
- Basic PCA and t-SNE implementation
- Single monolithic script
- Command-line only interface

---

## Approval

| Role | Name | Signature | Date |
|------|------|-----------|------|
| Author | AI Dev Course - L17 | | 2025-11-11 |
| Reviewer | | | |
| Approved | | | |

---

**Document Version History**

| Version | Date | Changes | Author |
|---------|------|---------|--------|
| 1.0 | 2025-11-11 | Initial PRD creation | Claude |
