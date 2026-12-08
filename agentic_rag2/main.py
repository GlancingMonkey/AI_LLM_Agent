"""
협업형 목차 작성 LangGraph 에이전트 - FastAPI 서버 진입점 (main.py)

- build_outline_graph()로 컴파일된 LangGraph + MemorySaver 인스턴스를 로드
- thread_id 기반 멀티턴 세션 관리: /start, /resume, /chat, /state/{thread_id}, /outline
- GAS 웹앱 시작 시 연결 확인용 GET /health 및 CORS 설정 포함
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# 동일 폴더 내 파이썬 모듈 직접 참조 (same-folder-py-import 규칙 준수)
from models import Task
from outline_agent import (
    DEFAULT_MODEL_NAME,
    MAX_REVISIONS,
    build_outline_graph,
    chat_outline_session,
    check_api_keys,
    resume_outline_session,
    start_outline_session,
)
from tools import get_chroma_document_count
from utils import get_outline

load_dotenv()

app = FastAPI(
    title="Collaborative Outline LangGraph Agent API",
    description="Tavily 웹 검색 + Chroma DB + Google Gemini + Human-in-the-Loop 협업형 목차 작성 서버",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://script.google.com",
        "https://script.googleusercontent.com",
        "*",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 컴파일된 LangGraph + MemorySaver 싱글톤 인스턴스
outline_graph = build_outline_graph()


class StartSessionRequest(BaseModel):
    message: str = Field(..., min_length=1, description="목차 작성 주제 또는 초기 요청")
    topic: str = Field("", description="명시적 주제 (미입력 시 message 사용)")
    thread_id: Optional[str] = Field(None, description="지정할 세션 ID (미입력 시 자동 생성)")
    current_path: str = Field("./outputs", description="목차 및 상태 파일 저장 디렉터리")
    persist_dir: str = Field("./chroma_db", description="Chroma DB 영구 저장 디렉터리")


class ResumeSessionRequest(BaseModel):
    thread_id: str = Field(..., min_length=1, description="재개할 세션 ID")
    feedback: str = Field(..., min_length=1, description="사용자 피드백 또는 최종 승인 메시지")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="사용자 메시지 (초기 요청, 피드백, 또는 승인)")
    thread_id: Optional[str] = Field(None, description="기존 세션 ID (없으면 신규 세션 자동 생성)")
    topic: str = Field("", description="명시적 주제 (선택)")
    current_path: str = Field("./outputs", description="출력 파일 저장 디렉터리")
    persist_dir: str = Field("./chroma_db", description="Chroma DB 영구 저장 디렉터리")


@app.get("/")
def root() -> Dict[str, Any]:
    """루트 헬스체크 응답"""
    return health_check()


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """GAS 웹앱 자동 연결 점검 및 Cloud Run 스모크 테스트용 헬스체크"""
    key_info = check_api_keys()
    return {
        "status": "ok",
        "service": "collaborative-outline-agent",
        "model": DEFAULT_MODEL_NAME,
        "max_revisions": MAX_REVISIONS,
        "google_api_key_configured": key_info["google_api_key_configured"],
        "tavily_api_key_configured": key_info["tavily_api_key_configured"],
        "warnings": key_info["warnings"],
        "chroma_chunks": get_chroma_document_count("./chroma_db"),
    }


@app.get("/graph")
def get_graph_structure() -> Dict[str, Any]:
    """컴파일된 LangGraph의 Mermaid 구조도를 반환합니다."""
    try:
        mermaid = outline_graph.get_graph().draw_mermaid()
    except Exception:
        mermaid = ""
    return {
        "status": "ok",
        "nodes": [
            "__start__",
            "supervisor",
            "web_search_agent",
            "vector_search_agent",
            "content_strategist",
            "communicator",
            "__end__",
        ],
        "mermaid": mermaid,
    }


@app.post("/start")
def api_start_session(payload: StartSessionRequest) -> Dict[str, Any]:
    """새로운 목차 작성 협업 세션을 시작하고 첫 초안/응답(interrupt 대기)을 반환합니다."""
    try:
        return start_outline_session(
            graph=outline_graph,
            user_message=payload.message,
            thread_id=payload.thread_id,
            topic=payload.topic,
            current_path=payload.current_path,
            persist_dir=payload.persist_dir,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"세션 시작 중 오류 발생: {exc}") from exc


@app.post("/resume")
def api_resume_session(payload: ResumeSessionRequest) -> Dict[str, Any]:
    """interrupt() 대기 중인 세션을 사용자 피드백 또는 최종 승인으로 재개합니다."""
    try:
        return resume_outline_session(
            graph=outline_graph,
            thread_id=payload.thread_id,
            user_feedback=payload.feedback,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"세션 재개 중 오류 발생: {exc}") from exc


@app.post("/chat")
def api_chat(payload: ChatRequest) -> Dict[str, Any]:
    """신규 세션 생성과 기존 세션 피드백/승인 재개를 단일 엔드포인트로 처리합니다."""
    try:
        return chat_outline_session(
            graph=outline_graph,
            message=payload.message,
            thread_id=payload.thread_id,
            topic=payload.topic,
            current_path=payload.current_path,
            persist_dir=payload.persist_dir,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"대화 처리 중 오류 발생: {exc}") from exc


@app.get("/state/{thread_id}")
def api_get_session_state(thread_id: str) -> Dict[str, Any]:
    """특정 thread_id의 현재 LangGraph 상태, 누적 목차 및 Task 이력을 조회합니다."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = outline_graph.get_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(status_code=404, detail=f"thread_id '{thread_id}' 세션을 찾을 수 없습니다.")

    values = snapshot.values
    tasks_raw = values.get("tasks") or []
    tasks_dicts = [t.to_dict() if isinstance(t, Task) else dict(t) for t in tasks_raw]

    return {
        "thread_id": thread_id,
        "next_nodes": list(snapshot.next) if snapshot.next else [],
        "topic": values.get("topic") or "",
        "outline": values.get("outline") or "",
        "is_approved": bool(values.get("is_approved", False)),
        "revision_count": int(values.get("revision_count") or 0),
        "current_path": values.get("current_path") or "./outputs",
        "tasks": tasks_dicts,
    }


@app.get("/outline")
def api_get_saved_outline(current_path: str = "./outputs") -> Dict[str, Any]:
    """저장된 outline.md 파일 내용을 조회합니다."""
    content = get_outline(current_path)
    return {
        "status": "ok",
        "path": str(Path(current_path) / "outline.md"),
        "exists": bool(content),
        "outline": content,
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8080))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
