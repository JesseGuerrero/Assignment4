"""Central configuration for the RAG pipeline."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

GENERATOR_MODEL = os.environ["GENERATOR_MODEL"]
GENERATOR_BASE_URL = os.environ["GENERATOR_BASE_URL"]
GENERATOR_API_KEY = os.environ["GENERATOR_API_KEY"]

TOP_K = 4
DISTANCE_METRIC = "cosine"

CHROMA_PATH = str(ROOT / "chroma_text")
STARTER_COLLECTION = "wiki_starter"
NEW_ITEMS_COLLECTION = "new_items"

STARTER_DATASET = "wikimedia/wikipedia"
STARTER_DATASET_CONFIG = "20231101.simple"
STARTER_SIZE = 5000
PASSAGE_CHAR_LIMIT = 1500

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
