from .Contriever import Contriever
# [ia-multitenant ②' 환경 적응] ColBERT(ragatouille)는 맥미니에 설치하지 않으므로 없으면 건너뛴다
try:
    from .ColBERT import ColBERT
except ImportError:
    ColBERT = None
from .GTE import GTE
from .BGE import BGE
from .NVEmbed import NVEmbed
from .Jina import JinaReranker
from .MixedBread import MixedBreadReranker


def create_retriever(name: str, dataset: str):
    """
    Method to create a retriever object
    """
    provider = name.lower()

    if provider == 'contriever':
        model = Contriever
    elif provider == 'colbert':
        model = ColBERT
    elif provider == 'gte':
        model = GTE
    elif provider == 'bge':
        model = BGE
    elif provider == 'nvembed':
        model = NVEmbed
    elif provider == 'jina':
        model = JinaReranker
    elif provider == 'mixedbread':
        model = MixedBreadReranker
    else:
        raise ValueError(f"ERROR: Unknown retriever {name}")
    return model(dataset)
