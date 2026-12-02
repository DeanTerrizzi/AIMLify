"""askdocs: a retrieval-augmented question-answering system, with an honest evaluation."""
from .chunking import Chunk, build_chunks, load_lessons
from .bm25 import BM25, tokenize
from .dense import DenseIndex, TfidfEmbedder
from .hybrid import HybridRetriever, reciprocal_rank_fusion
from .evaluate import evaluate
from .answer import answer

__all__ = ['Chunk', 'build_chunks', 'load_lessons', 'BM25', 'tokenize', 'DenseIndex', 'TfidfEmbedder', 'HybridRetriever', 'reciprocal_rank_fusion', 'evaluate', 'answer']
