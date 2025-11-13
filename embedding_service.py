"""
Embedding Service Module
Handles OpenAI API calls and embedding caching
"""

import json
import os
from typing import List
import numpy as np
from openai import OpenAI
import pandas as pd


class EmbeddingService:
    """Service for generating and caching sentence embeddings"""

    def __init__(self, api_key: str, embedding_model: str = "text-embedding-3-small"):
        """
        Initialize the embedding service

        Args:
            api_key: OpenAI API key
            embedding_model: Model name for embeddings
        """
        self.client = OpenAI(api_key=api_key)
        self.embedding_model = embedding_model
        self.embeddings = None

    def load_data(self, csv_path: str) -> pd.DataFrame:
        """
        Load sentences from CSV file

        Args:
            csv_path: Path to CSV file

        Returns:
            DataFrame with sentences and categories
        """
        print(f"Loading data from {csv_path}...")
        df = pd.read_csv(csv_path, encoding='utf-8')

        # Clean column names
        df.columns = df.columns.str.strip()

        # Rename if needed
        if 'Senence' in df.columns:
            df = df.rename(columns={'Senence': 'Sentence'})

        # Remove any rows with empty sentences
        df = df.dropna(subset=['Sentence'])

        print(f"Loaded {len(df)} sentences")
        print(f"Categories: {df['Category'].value_counts().to_dict()}")
        return df

    def get_embeddings(
        self,
        sentences: List[str],
        cache_file: str = "embeddings_cache.json",
        progress_callback=None
    ) -> np.ndarray:
        """
        Get embeddings from OpenAI API with caching

        Args:
            sentences: List of sentences to embed
            cache_file: Path to cache file
            progress_callback: Optional callback function(current, total, sentence)

        Returns:
            Numpy array of embeddings
        """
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
        embeddings_list = []
        total = len(sentences)

        for idx, sentence in enumerate(sentences):
            print(f"  Processing {idx+1}/{total}: {sentence[:50]}...")

            # Call progress callback if provided
            if progress_callback:
                progress_callback(idx + 1, total, sentence)

            response = self.client.embeddings.create(
                input=sentence,
                model=self.embedding_model
            )
            embeddings_list.append(response.data[0].embedding)

        self.embeddings = np.array(embeddings_list)
        print(f"Generated embeddings with shape: {self.embeddings.shape}")

        # Cache the results
        self._cache_embeddings(cache_file, self.embeddings)

        return self.embeddings

    def _cache_embeddings(self, cache_file: str, embeddings: np.ndarray):
        """
        Save embeddings to cache file

        Args:
            cache_file: Path to cache file
            embeddings: Embeddings array to cache
        """
        cache_data = {
            'model': self.embedding_model,
            'embeddings': embeddings.tolist()
        }
        with open(cache_file, 'w') as f:
            json.dump(cache_data, f)
        print(f"Cached embeddings to {cache_file}")

    @staticmethod
    def load_api_key(api_key_file: str = "api_keys.txt") -> str:
        """
        Load OpenAI API key from file

        Args:
            api_key_file: Path to API key file

        Returns:
            API key string

        Raises:
            ValueError: If API key not found
        """
        if not os.path.exists(api_key_file):
            raise ValueError(f"API key file not found: {api_key_file}")

        with open(api_key_file, 'r') as f:
            for line in f:
                if line.startswith('OPENAI_API_KEY='):
                    api_key = line.split('=', 1)[1].strip()
                    if api_key:
                        return api_key

        raise ValueError("OPENAI_API_KEY not found in api_keys.txt")
