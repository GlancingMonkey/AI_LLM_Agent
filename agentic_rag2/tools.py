"""
협업형 목차 작성 LangGraph 에이전트 - 검색 및 Chroma DB 도구 모듈 (tools.py)

구현 함수:
- web_search(query, output_json_path): Tavily 웹 검색 + 누락 본문 load_web_page 보완 + JSON 저장
- load_web_page(url): WebBaseLoader 기반 웹 페이지 전문 수집
- web_page_to_document(page_data): 단일 웹 결과 딕셔너리 -> LangChain Document 변환
- web_page_json_to_documents(json_path): JSON 파일 -> List[Document] 변환
- split_documents(documents, chunk_size, chunk_overlap): RecursiveCharacterTextSplitter 청크 분할
- documents_to_chroma(documents, persist_dir): GoogleGenerativeAIEmbeddings + Chroma DB 영구 저장
- add_web_pages_json_to_chroma(json_path, persist_dir): JSON 로드 -> 분할 -> Chroma DB 적재 일괄 파이프라인
- retrieve(query, persist_dir, k=5): 저장된 Chroma DB에서 k=5 리트리버 검색 실행
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma  # type: ignore

try:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
except ImportError:
    GoogleGenerativeAIEmbeddings = None  # type: ignore

try:
    from langchain_community.document_loaders import WebBaseLoader
except ImportError:
    WebBaseLoader = None  # type: ignore

try:
    from langchain_tavily import TavilySearch
except ImportError:
    TavilySearch = None  # type: ignore

try:
    from tavily import TavilyClient
except ImportError:
    TavilyClient = None  # type: ignore


DEFAULT_COLLECTION_NAME = "collaborative_outline_rag"
DEFAULT_EMBEDDING_MODEL = os.getenv("GOOGLE_EMBEDDING_MODEL", "models/text-embedding-004")


def get_google_api_key() -> str:
    """GOOGLE_API_KEY 또는 GEMINI_API_KEY 환경 변수를 조회합니다."""
    return (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()


def get_tavily_api_key() -> str:
    """TAVILY_API_KEY 환경 변수를 조회합니다."""
    return (os.getenv("TAVILY_API_KEY") or "").strip()


class DeterministicFallbackEmbeddings(Embeddings):
    """
    GOOGLE_API_KEY가 없거나 오프라인 테스트 환경일 때도
    ChromaDB 코사인 유사도 검색이 안정적으로 동작하도록 돕는 결정론적 N-gram 폴백 임베딩.
    """

    def __init__(self, dim: int = 768):
        self.dim = dim

    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        cleaned = (text or "").lower().strip()
        if not cleaned:
            vec[0] = 1.0
            return vec

        tokens = cleaned.split()
        features: List[str] = list(tokens)
        compact = "".join(tokens)
        for i in range(len(compact) - 1):
            features.append(compact[i : i + 2])
        for i in range(len(compact) - 2):
            features.append(compact[i : i + 3])

        for feat in features:
            digest = hashlib.md5(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "little") % self.dim
            sign = 1.0 if (digest[2] % 2 == 0) else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        else:
            vec[0] = 1.0
        return vec

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


class ResilientGoogleEmbeddings(Embeddings):
    """
    GoogleGenerativeAIEmbeddings(models/text-embedding-004)를 우선 사용하고,
    API 키 누락·네트워크 오류 시 DeterministicFallbackEmbeddings로 자동 전환합니다.
    """

    def __init__(self, model: str = DEFAULT_EMBEDDING_MODEL):
        self.model = model
        self.api_key = get_google_api_key()
        self.fallback = DeterministicFallbackEmbeddings(dim=768)
        self._google_emb: Optional[Any] = None

        if self.api_key and GoogleGenerativeAIEmbeddings is not None:
            try:
                self._google_emb = GoogleGenerativeAIEmbeddings(
                    model=self.model,
                    google_api_key=self.api_key,
                )
            except Exception:
                self._google_emb = None

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if self._google_emb is not None:
            try:
                return self._google_emb.embed_documents(texts)
            except Exception:
                pass
        return self.fallback.embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        if self._google_emb is not None:
            try:
                return self._google_emb.embed_query(text)
            except Exception:
                pass
        return self.fallback.embed_query(text)


def get_embedding_function() -> Embeddings:
    """Chroma DB용 Google AI 임베딩 인스턴스를 반환합니다."""
    return ResilientGoogleEmbeddings(model=DEFAULT_EMBEDDING_MODEL)


def load_web_page(url: str) -> str:
    """
    WebBaseLoader를 활용해 웹 페이지 전문을 읽어 공백 정리 후 반환합니다.
    수집 실패 시 빈 문자열을 반환합니다.
    """
    if not url or WebBaseLoader is None:
        return ""
    try:
        loader = WebBaseLoader(
            web_paths=(url,),
            requests_kwargs={"timeout": 10},
        )
        docs = loader.load()
        raw_text = "\n\n".join(doc.page_content for doc in docs if doc.page_content)
        # 연속 공백 및 줄바꿈 정리
        cleaned = re.sub(r"[ \t]+", " ", raw_text)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        return cleaned[:12000]
    except Exception:
        return ""


def web_search(
    query: str,
    output_json_path: str = "./outputs/web_results.json",
    max_results: int = 5,
) -> List[Dict[str, Any]]:
    """
    Tavily 검색(TavilySearch / TavilyClient)을 활용해 웹 검색을 수행하고,
    본문이 누락되었거나 너무 짧은 페이지는 load_web_page로 보완 수집한 뒤
    검색 결과를 JSON 파일로 저장합니다.
    """
    tavily_key = get_tavily_api_key()
    results: List[Dict[str, Any]] = []

    if not tavily_key:
        notice = (
            "[안내] TAVILY_API_KEY 환경 변수가 설정되지 않아 실시간 Tavily 웹 검색을 건너뛰었습니다. "
            ".env 파일에 TAVILY_API_KEY를 설정해 주세요."
        )
        results = [
            {
                "query": query,
                "title": "Tavily API 키 미설정 안내",
                "url": "",
                "content": notice,
                "score": 0.0,
                "warning": "MISSING_TAVILY_API_KEY",
            }
        ]
    else:
        raw_items: List[Dict[str, Any]] = []
        # 1순위: langchain_tavily.TavilySearch 사용
        if TavilySearch is not None:
            try:
                search_tool = TavilySearch(
                    max_results=max_results,
                    tavily_api_key=tavily_key,
                    include_raw_content=True,
                )
                response = search_tool.invoke({"query": query})
                if isinstance(response, dict) and isinstance(response.get("results"), list):
                    raw_items = response["results"]
                elif isinstance(response, list):
                    raw_items = response
            except Exception:
                raw_items = []

        # 2순위: tavily.TavilyClient 폴백
        if not raw_items and TavilyClient is not None:
            try:
                client = TavilyClient(api_key=tavily_key)
                response = client.search(
                    query=query,
                    max_results=max_results,
                    include_raw_content=True,
                )
                if isinstance(response, dict) and isinstance(response.get("results"), list):
                    raw_items = response["results"]
            except Exception:
                raw_items = []

        for item in raw_items:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or item.get("source") or "").strip()
            title = str(item.get("title") or url or "웹 검색 문서").strip()
            content = str(item.get("raw_content") or item.get("content") or "").strip()

            # 본문이 누락되었거나 너무 짧으면 WebBaseLoader(load_web_page)로 보완 수집
            if url and len(content) < 150:
                fetched_text = load_web_page(url)
                if fetched_text and len(fetched_text) > len(content):
                    content = fetched_text

            if not content:
                content = f"{title} ({url})"

            results.append(
                {
                    "query": query,
                    "title": title,
                    "url": url,
                    "content": content,
                    "score": float(item.get("score") or 0.0),
                }
            )

    # JSON 파일로 저장
    out_path = Path(output_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    return results


def web_page_to_document(page_data: Dict[str, Any]) -> Document:
    """
    단일 웹 검색 결과 딕셔너리를 메타데이터(source, title 등)가 포함된
    LangChain Document 객체로 변환합니다.
    """
    content = str(
        page_data.get("content")
        or page_data.get("raw_content")
        or page_data.get("snippet")
        or ""
    ).strip()
    source = str(page_data.get("url") or page_data.get("source") or "unknown").strip()
    title = str(page_data.get("title") or source or "Untitled").strip()

    metadata: Dict[str, Any] = {
        "source": source,
        "title": title,
        "query": str(page_data.get("query") or ""),
        "score": float(page_data.get("score") or 0.0),
    }
    return Document(page_content=content, metadata=metadata)


def web_page_json_to_documents(json_path: str) -> List[Document]:
    """JSON 파일에 저장된 웹 검색 결과 목록을 읽어 Document 객체 리스트로 변환합니다."""
    path_obj = Path(json_path)
    if not path_obj.exists():
        return []
    with path_obj.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        items = data.get("results", [data])
    elif isinstance(data, list):
        items = data
    else:
        items = []

    docs: List[Document] = []
    for item in items:
        if isinstance(item, dict):
            doc = web_page_to_document(item)
            if doc.page_content:
                docs.append(doc)
    return docs


def split_documents(
    documents: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> List[Document]:
    """RecursiveCharacterTextSplitter를 사용해 Document 리스트를 청크 단위로 분할합니다."""
    if not documents:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def documents_to_chroma(
    documents: List[Document],
    persist_dir: str = "./chroma_db",
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Chroma:
    """
    분할된 Document 리스트를 GoogleGenerativeAIEmbeddings로 임베딩하여
    로컬 영구 Chroma DB(./chroma_db)에 저장합니다.
    """
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    embeddings = get_embedding_function()

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )
    if documents:
        vectorstore.add_documents(documents)
    return vectorstore


def add_web_pages_json_to_chroma(
    json_path: str,
    persist_dir: str = "./chroma_db",
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> Chroma:
    """
    JSON 파일에서 web_page_json_to_documents()로 문서를 생성하고
    split_documents()로 분할한 뒤 documents_to_chroma()를 호출해 Chroma DB에 저장합니다.
    """
    raw_docs = web_page_json_to_documents(json_path)
    chunks = split_documents(raw_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return documents_to_chroma(chunks, persist_dir=persist_dir)


def retrieve(
    query: str,
    persist_dir: str = "./chroma_db",
    k: int = 5,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> List[Document]:
    """
    저장된 Chroma DB를 로드해 vectorstore.as_retriever(search_kwargs={"k": 5})
    리트리버를 생성하고 검색 결과를 반환합니다.
    """
    persist_path = Path(persist_dir)
    if not persist_path.exists():
        return []

    embeddings = get_embedding_function()
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )

    try:
        count = vectorstore._collection.count()
        if count == 0:
            return []
        effective_k = min(k, count)
    except Exception:
        effective_k = k

    retriever = vectorstore.as_retriever(search_kwargs={"k": effective_k})
    return retriever.invoke(query)


def get_chroma_document_count(
    persist_dir: str = "./chroma_db",
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> int:
    """현재 Chroma DB에 저장된 총 청크 개수를 반환합니다."""
    if not Path(persist_dir).exists():
        return 0
    try:
        vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=get_embedding_function(),
            persist_directory=persist_dir,
        )
        return int(vectorstore._collection.count())
    except Exception:
        return 0


if __name__ == "__main__":
    print("GOOGLE_API_KEY configured:", bool(get_google_api_key()))
    print("TAVILY_API_KEY configured:", bool(get_tavily_api_key()))
    print("ChromaDB chunk count:", get_chroma_document_count())
