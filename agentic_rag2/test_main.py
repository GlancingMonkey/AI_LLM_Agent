"""
협업형 목차 작성 LangGraph 에이전트 단위 및 통합 테스트 (test_main.py)
"""

from __future__ import annotations

import json
from pathlib import Path

from main import (
    ChatRequest,
    ResumeSessionRequest,
    StartSessionRequest,
    api_chat,
    api_get_saved_outline,
    api_get_session_state,
    api_resume_session,
    api_start_session,
    get_graph_structure,
    health_check,
)
from models import Task
from tools import (
    add_web_pages_json_to_chroma,
    retrieve,
    split_documents,
    web_page_json_to_documents,
    web_page_to_document,
)
from utils import get_outline, save_outline, save_state


def test_models_and_utils(tmp_path: Path):
    """Task 모델(to_dict) 및 utils(save_outline, get_outline, save_state) 검증"""
    task = Task(agent="content_strategist", description="초안 작성")
    assert task.done is False
    task.mark_done()
    assert task.done is True
    assert task.done_at is not None

    task_dict = task.to_dict()
    assert task_dict["agent"] == "content_strategist"
    assert task_dict["done"] is True

    # 빈 경로에서 get_outline은 빈 문자열 반환
    assert get_outline(str(tmp_path)) == ""

    saved_md = save_outline(str(tmp_path), "# 테스트 목차\n\n## 1장. 개요\n")
    assert Path(saved_md).exists()
    assert "테스트 목차" in get_outline(str(tmp_path))

    state_file = tmp_path / "state.json"
    saved_state = save_state({"topic": "테스트", "tasks": [task]}, str(state_file))
    assert Path(saved_state).exists()
    loaded = json.loads(state_file.read_text(encoding="utf-8"))
    assert loaded["tasks"][0]["agent"] == "content_strategist"


def test_tools_document_pipeline_and_chroma(tmp_path: Path):
    """tools.py: JSON -> Document -> split_documents -> ChromaDB -> retrieve(k=5) 파이프라인 검증"""
    sample_pages = [
        {
            "title": "2040 서울도시기본계획 핵심 요약",
            "url": "https://example.seoul.go.kr/plan2040",
            "content": "2040 서울도시기본계획은 보행일상권 조성, 수변 중심 공간 재편, 용산국제업무지구 초고밀 입체복합개발을 핵심 전략으로 제시한다. " * 15,
            "query": "서울시 2040 도시계획",
            "score": 0.95,
        },
        {
            "title": "용산국제업무지구 개발 방향",
            "url": "https://example.seoul.go.kr/yongsan",
            "content": "용산정비창 부지는 최대 용적률 1700% 수준의 랜드마크 오피스와 50% 이상 녹지 및 공개공지 확보를 목표로 추진된다. " * 15,
            "query": "용산국제업무지구",
            "score": 0.92,
        },
    ]
    json_file = tmp_path / "web_results.json"
    json_file.write_text(json.dumps(sample_pages, ensure_ascii=False), encoding="utf-8")

    single_doc = web_page_to_document(sample_pages[0])
    assert single_doc.metadata["source"] == "https://example.seoul.go.kr/plan2040"

    docs = web_page_json_to_documents(str(json_file))
    assert len(docs) == 2

    chunks = split_documents(docs, chunk_size=300, chunk_overlap=50)
    assert len(chunks) >= 2

    chroma_dir = str(tmp_path / "chroma_db")
    add_web_pages_json_to_chroma(str(json_file), persist_dir=chroma_dir, chunk_size=300, chunk_overlap=50)

    retrieved = retrieve("용산국제업무지구 용적률과 녹지 계획", persist_dir=chroma_dir, k=5)
    assert len(retrieved) >= 1
    assert any("용산" in d.page_content or "서울" in d.page_content for d in retrieved)


def test_collaborative_outline_hitl_lifecycle(tmp_path: Path):
    """
    FastAPI + LangGraph Human-in-the-Loop 전체 수명주기 검증:
    1) /health & /graph 구조 확인
    2) /start: 초안 생성 -> interrupt() 피드백 대기
    3) /resume: 수정 피드백 반영 -> 버전 증가(v2) -> 재대기
    4) /resume: 최종 승인 -> ./outputs/outline.md, final_outline.md, state.json 저장 및 완료
    """
    health = health_check()
    assert health["status"] == "ok"

    graph_info = get_graph_structure()
    assert "supervisor" in graph_info["nodes"]
    assert "web_search_agent" in graph_info["nodes"]
    assert "vector_search_agent" in graph_info["nodes"]
    assert "content_strategist" in graph_info["nodes"]
    assert "communicator" in graph_info["nodes"]

    out_dir = str(tmp_path / "outputs")
    chroma_dir = str(tmp_path / "chroma_db")

    # 1단계: 초안 작성 시작 (/start)
    start_res = api_start_session(
        StartSessionRequest(
            message="2040 서울도시기본계획과 용산국제업무지구 연계 보고서 목차 초안을 작성해줘",
            current_path=out_dir,
            persist_dir=chroma_dir,
        )
    )
    tid = start_res["thread_id"]
    assert start_res["status"] == "waiting_for_feedback"
    assert start_res["is_approved"] is False
    assert start_res["revision_count"] >= 1
    assert len(start_res["outline"]) > 30

    # 2단계: 수정 피드백 반영 (/resume)
    revise_res = api_resume_session(
        ResumeSessionRequest(
            thread_id=tid,
            feedback="한강 수변 공간 연계 및 GTX-B 교통 허브 전략 챕터를 추가해서 수정해줘",
        )
    )
    assert revise_res["status"] == "waiting_for_feedback"
    assert revise_res["is_approved"] is False
    assert revise_res["revision_count"] == start_res["revision_count"] + 1

    # 3단계: 최종 승인 (/resume)
    approve_res = api_resume_session(
        ResumeSessionRequest(
            thread_id=tid,
            feedback="최종 확정합니다. 저장해줘!",
        )
    )
    assert approve_res["status"] == "approved"
    assert approve_res["is_approved"] is True
    assert approve_res["saved_files"] is not None
    assert Path(out_dir, "outline.md").exists()
    assert Path(out_dir, "final_outline.md").exists()
    assert Path(out_dir, "state.json").exists()

    # 상태 및 저장된 목차 조회 검증
    state_res = api_get_session_state(tid)
    assert state_res["is_approved"] is True
    assert len(state_res["tasks"]) >= 3

    saved_res = api_get_saved_outline(out_dir)
    assert saved_res["exists"] is True


def test_web_search_to_vector_search_route(tmp_path: Path):
    """최신 트렌드 웹 검색 요청 시 web_search_agent -> vector_search_agent -> communicator 경로 및 세션 격리 검증"""
    out_dir = str(tmp_path / "outputs_web")
    chroma_dir = str(tmp_path / "chroma_web")

    # 이전 세션이 남긴 outline.md가 디스크에 존재하더라도 새 웹 검색 세션은 검색 요약을 우선 표시해야 함
    save_outline(out_dir, "# 이전 세션의 목차\n")

    res = api_chat(
        ChatRequest(
            message="2026년 최신 AI 에이전트 트렌드 웹 검색으로 조사해줘",
            current_path=out_dir,
            persist_dir=chroma_dir,
        )
    )
    assert res["status"] == "waiting_for_feedback"
    agents_executed = [t["agent"] for t in res["tasks"]]
    assert "web_search_agent" in agents_executed
    assert "vector_search_agent" in agents_executed
    assert "웹 검색 완료" in res["message"] or "벡터 DB 검색" in res["message"]
    assert "이전 세션의 목차" not in res["message"]
    assert Path(out_dir, "web_results.json").exists()
