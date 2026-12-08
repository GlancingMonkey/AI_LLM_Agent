"""
협업형 목차 작성 LangGraph 에이전트 - 그래프 및 노드 모듈 (outline_agent.py)

5개 핵심 노드:
1. supervisor: 요청·대화 맥락·Task 상태를 분석해 다음 에이전트로 라우팅
2. web_search_agent: Tavily 웹 검색 -> JSON 저장 -> Chroma DB 적재 -> 요약 메시지 추가
3. vector_search_agent: Chroma DB 리트리버(k=5) 검색 -> 관련 자료 요약 추가
4. content_strategist: 검색 결과·기존 목차(get_outline)·피드백을 종합해 마크다운 목차 작성/수정 및 save_outline 저장
5. communicator: 사용자와 소통하며 interrupt()로 피드백/승인 대기, 최종 승인 시 outline.md & state.json 저장

그래프 연결 구조:
START -> supervisor --(route_supervisor)--> {content_strategist, web_search_agent, vector_search_agent, communicator}
web_search_agent -> vector_search_agent -> communicator -> END
content_strategist -> communicator -> END
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

# 동일 폴더 내 파이썬 모듈 직접 참조 (same-folder-py-import 규칙 준수)
from models import AgentName, Task
from tools import (
    add_web_pages_json_to_chroma,
    get_chroma_document_count,
    get_google_api_key,
    get_tavily_api_key,
    retrieve,
    web_search,
)
from utils import get_outline, save_outline, save_state

load_dotenv()

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError:
    ChatGoogleGenerativeAI = None  # type: ignore


DEFAULT_MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
MAX_REVISIONS = int(os.getenv("MAX_OUTLINE_REVISIONS", "5"))

APPROVAL_KEYWORDS = (
    "승인",
    "확정",
    "최종 확정",
    "최종 승인",
    "좋아",
    "좋습니다",
    "완벽",
    "저장해",
    "저장해줘",
    "마무리",
    "끝내",
    "approve",
    "approved",
    "confirm",
    "finalize",
    "ok",
    "lgtm",
)

WEB_SEARCH_KEYWORDS = (
    "최신",
    "트렌드",
    "뉴스",
    "검색",
    "조사",
    "웹",
    "동향",
    "사례",
    "2025",
    "2026",
    "tavily",
    "trend",
    "search",
    "research",
)

VECTOR_SEARCH_KEYWORDS = (
    "벡터",
    "기존 자료",
    "내부 문서",
    "레퍼런스",
    "chroma",
    "크로마",
    "저장된 문서",
    "참고자료 조회",
    "문서 검색",
)

REVISION_KEYWORDS = (
    "수정",
    "추가",
    "삭제",
    "변경",
    "보완",
    "반영",
    "바꿔",
    "넣어",
    "빼줘",
    "다시",
    "목차",
    "초안",
    "작성",
    "기획",
    "챕터",
    "chapter",
    "outline",
)


# =====================================================================
# 1. 상태(State) 및 라우팅 구조화 모델 정의
# =====================================================================
class OutlineState(TypedDict):
    """협업형 목차 작성 LangGraph StateGraph 상태 스키마"""

    messages: Annotated[List[AnyMessage | str], add_messages]
    tasks: List[Task]
    topic: str
    outline: str
    is_approved: bool
    revision_count: int
    current_path: str
    next_agent: str
    web_results_path: str
    persist_dir: str


class SupervisorDecision(BaseModel):
    """Supervisor 노드가 다음 실행 에이전트와 작업 설명을 구조화하여 결정하는 모델"""

    next_agent: AgentName = Field(
        ...,
        description=(
            "다음에 실행할 에이전트: "
            "'web_search_agent'(최신 트렌드·외부 자료 조사 필요), "
            "'vector_search_agent'(기존 내부 문서·ChromaDB 검색 필요), "
            "'content_strategist'(목차 초안 작성 또는 피드백 기반 목차 수정 필요), "
            "'communicator'(사용자에게 추가 질문하거나 최종 승인/피드백 처리 필요)"
        ),
    )
    task_description: str = Field(
        ...,
        description="선택된 에이전트가 수행해야 할 구체적인 작업 설명 (한국어)",
    )
    extracted_topic: Optional[str] = Field(
        default=None,
        description="대화에서 파악된 목차 작성 주제 (파악 가능할 때만 입력)",
    )


# =====================================================================
# 2. 내부 헬퍼 함수 (LLM 초기화, 환경 변수 점검, 메시지/태스크 유틸)
# =====================================================================
def check_api_keys() -> Dict[str, Any]:
    """GOOGLE_API_KEY와 TAVILY_API_KEY 설정 상태를 점검하고 안내 메시지를 반환합니다."""
    google_ok = bool(get_google_api_key())
    tavily_ok = bool(get_tavily_api_key())
    warnings: List[str] = []
    if not google_ok:
        warnings.append(
            "GOOGLE_API_KEY(또는 GEMINI_API_KEY)가 설정되지 않았습니다. "
            ".env 파일에 Google AI API 키를 입력하면 Gemini 기반 목차 생성 및 라우팅이 활성화됩니다."
        )
    if not tavily_ok:
        warnings.append(
            "TAVILY_API_KEY가 설정되지 않았습니다. "
            ".env 파일에 Tavily API 키를 입력하면 실시간 웹 검색 수집 기능이 활성화됩니다."
        )
    return {
        "google_api_key_configured": google_ok,
        "tavily_api_key_configured": tavily_ok,
        "warnings": warnings,
    }


def _get_llm(temperature: float = 0.2) -> Optional[Any]:
    """ChatGoogleGenerativeAI 모델 인스턴스를 생성합니다."""
    api_key = get_google_api_key()
    if not api_key or ChatGoogleGenerativeAI is None:
        return None
    try:
        return ChatGoogleGenerativeAI(
            model=DEFAULT_MODEL_NAME,
            google_api_key=api_key,
            temperature=temperature,
        )
    except Exception:
        return None


def _get_latest_human_text(messages: List[AnyMessage | str]) -> str:
    """메시지 이력에서 가장 최근 사용자(Human) 발화 텍스트를 추출합니다."""
    for msg in reversed(messages or []):
        if isinstance(msg, HumanMessage):
            return str(msg.content).strip()
        if isinstance(msg, dict) and msg.get("role") == "user":
            return str(msg.get("content") or "").strip()
        if isinstance(msg, str) and msg.strip():
            return msg.strip()
    return ""


def _is_approval_message(text: str) -> bool:
    """사용자 메시지가 목차 최종 승인/확정 의도인지 판별합니다."""
    lowered = (text or "").strip().lower()
    if not lowered:
        return False
    # 수정 요청 키워드가 함께 있으면 승인이 아니라 수정 요청으로 간주
    negative_override = ("수정", "변경", "추가", "삭제", "보완", "다시", "바꿔", "빼줘", "넣어")
    if any(kw in lowered for kw in negative_override):
        return False
    return any(kw in lowered for kw in APPROVAL_KEYWORDS)


def _format_recent_messages(messages: List[AnyMessage | str], limit: int = 8) -> str:
    """최근 대화 및 에이전트 메시지를 프롬프트 컨텍스트 문자열로 변환합니다."""
    lines: List[str] = []
    for msg in (messages or [])[-limit:]:
        if isinstance(msg, HumanMessage):
            lines.append(f"[사용자] {msg.content}")
        elif isinstance(msg, AIMessage):
            speaker = msg.name or "assistant"
            lines.append(f"[{speaker}] {msg.content}")
        elif isinstance(msg, SystemMessage):
            lines.append(f"[system] {msg.content}")
        else:
            lines.append(f"[msg] {msg}")
    return "\n".join(lines)


def _complete_latest_task(tasks: List[Task], agent: AgentName, fallback_desc: str) -> List[Task]:
    """해당 에이전트의 미완료 Task를 찾아 완료 처리(done=True, done_at 기록)합니다."""
    updated = [t.model_copy(deep=True) if isinstance(t, Task) else Task(**t) for t in (tasks or [])]
    for task in reversed(updated):
        if task.agent == agent and not task.done:
            task.mark_done()
            return updated
    new_task = Task(agent=agent, description=fallback_desc).mark_done()
    updated.append(new_task)
    return updated


def _heuristic_supervisor_decision(
    user_text: str,
    topic: str,
    outline: str,
    revision_count: int,
    persist_dir: str,
) -> SupervisorDecision:
    """LLM 호출이 불가능하거나 예외가 발생할 때 규칙 기반으로 다음 에이전트를 결정합니다."""
    lowered = user_text.lower()
    effective_topic = topic or user_text

    # 1. 이미 목차가 있고 최종 승인 의도이면 즉시 communicator로 이동
    if outline and _is_approval_message(user_text):
        return SupervisorDecision(
            next_agent="communicator",
            task_description="사용자 최종 승인 확인 및 최종 목차·상태 파일 저장",
            extracted_topic=effective_topic,
        )

    # 2. 무한 수정 루프 방지 안전장치
    if revision_count >= MAX_REVISIONS:
        return SupervisorDecision(
            next_agent="communicator",
            task_description=f"최대 수정 횟수({MAX_REVISIONS}회) 도달 안내 및 최종 승인 요청",
            extracted_topic=effective_topic,
        )

    # 3. 주제가 너무 모호하거나 비어 있으면 사용자에게 구체화 질문
    if len(effective_topic.strip()) < 3:
        return SupervisorDecision(
            next_agent="communicator",
            task_description="목차 작성 주제를 구체화하기 위한 추가 질문 전달",
            extracted_topic=effective_topic,
        )

    # 4. 최신 트렌드 / 외부 검색 요청이 명시된 경우
    if any(kw in lowered for kw in WEB_SEARCH_KEYWORDS):
        return SupervisorDecision(
            next_agent="web_search_agent",
            task_description=f"'{effective_topic}' 관련 최신 트렌드 및 외부 자료 Tavily 웹 검색",
            extracted_topic=effective_topic,
        )

    # 5. 기존 내부 문서 / ChromaDB 벡터 검색 요청이 명시된 경우
    if any(kw in lowered for kw in VECTOR_SEARCH_KEYWORDS):
        return SupervisorDecision(
            next_agent="vector_search_agent",
            task_description=f"'{effective_topic}' 관련 ChromaDB 내부 문서 벡터 검색",
            extracted_topic=effective_topic,
        )

    # 6. 목차 초안 작성 또는 수정 요청 (기본 핵심 플로우)
    if outline or any(kw in lowered for kw in REVISION_KEYWORDS) or len(user_text) >= 4:
        action = "사용자 피드백 반영 목차 수정" if outline else "요구사항 기반 목차 초안 작성"
        return SupervisorDecision(
            next_agent="content_strategist",
            task_description=f"'{effective_topic}' {action}",
            extracted_topic=effective_topic,
        )

    return SupervisorDecision(
        next_agent="communicator",
        task_description="사용자 요청 확인 및 협업 방향 안내",
        extracted_topic=effective_topic,
    )


# =====================================================================
# 3. 5개 핵심 노드 정의
# =====================================================================
def supervisor(state: OutlineState) -> Dict[str, Any]:
    """
    [노드 1: supervisor]
    사용자의 요청, 대화 맥락(messages), tasks, 현재 목차(outline) 및 수정 횟수를 분석해
    다음에 실행할 에이전트를 결정하고 Task를 등록합니다.
    """
    messages = state.get("messages") or []
    tasks = [t.model_copy(deep=True) if isinstance(t, Task) else Task(**t) for t in (state.get("tasks") or [])]
    topic = (state.get("topic") or "").strip()
    current_path = state.get("current_path") or "./outputs"
    persist_dir = state.get("persist_dir") or "./chroma_db"
    revision_count = int(state.get("revision_count") or 0)
    outline = (state.get("outline") or "").strip() or (get_outline(current_path) if revision_count > 0 else "")

    user_text = _get_latest_human_text(messages)
    if not topic and user_text and not _is_approval_message(user_text):
        topic = user_text

    # 안전장치 1: 최종 승인 의도가 명확하면 즉시 communicator로 라우팅
    if outline and _is_approval_message(user_text):
        decision = SupervisorDecision(
            next_agent="communicator",
            task_description="최종 승인 의사 확인 및 최종 목차/상태 저장 처리",
            extracted_topic=topic,
        )
    # 안전장치 2: 최대 수정 횟수 초과 시 무한 루프 차단
    elif revision_count >= MAX_REVISIONS and not any(kw in user_text.lower() for kw in WEB_SEARCH_KEYWORDS):
        decision = SupervisorDecision(
            next_agent="communicator",
            task_description=f"최대 수정 횟수({MAX_REVISIONS}회) 도달로 최종 승인 또는 종료 확인",
            extracted_topic=topic,
        )
    else:
        decision = None
        llm = _get_llm(temperature=0.0)
        if llm is not None:
            try:
                structured_supervisor = llm.with_structured_output(SupervisorDecision)
                chroma_count = get_chroma_document_count(persist_dir)
                sys_prompt = (
                    "당신은 협업형 목차 작성 멀티 에이전트 시스템의 총괄 오케스트레이터(Supervisor)입니다.\n"
                    "대화 맥락과 현재 상태를 보고 다음 중 정확히 하나의 에이전트를 선택하세요:\n"
                    "1. web_search_agent: 최신 트렌드, 외부 자료 조사, 웹 검색이 필요한 경우\n"
                    "2. vector_search_agent: Chroma DB에 적재된 기존 내부 문서/레퍼런스 조회가 필요한 경우\n"
                    "3. content_strategist: 수집된 자료나 사용자 요구사항/피드백을 바탕으로 목차 초안을 작성하거나 수정해야 하는 경우\n"
                    "4. communicator: 주제가 불명확해 추가 질문이 필요하거나, 이미 완성된 목차에 대한 최종 승인/응답만 전달하면 되는 경우\n\n"
                    f"- 현재 주제(topic): {topic or '(미정)'}\n"
                    f"- 기존 목차 존재 여부: {'있음' if outline else '없음'}\n"
                    f"- 누적 수정 횟수: {revision_count}/{MAX_REVISIONS}\n"
                    f"- ChromaDB 저장 청크 수: {chroma_count}"
                )
                history_text = _format_recent_messages(messages, limit=8)
                decision = structured_supervisor.invoke(
                    [
                        SystemMessage(content=sys_prompt),
                        HumanMessage(content=f"대화 이력:\n{history_text}\n\n최근 사용자 요청: {user_text}"),
                    ]
                )
            except Exception:
                decision = None

        if decision is None:
            decision = _heuristic_supervisor_decision(
                user_text=user_text,
                topic=topic,
                outline=outline,
                revision_count=revision_count,
                persist_dir=persist_dir,
            )

    final_topic = (decision.extracted_topic or topic or user_text).strip()
    new_task = Task(
        agent=decision.next_agent,
        done=False,
        description=decision.task_description,
    )
    tasks.append(new_task)

    return {
        "topic": final_topic,
        "outline": outline,
        "tasks": tasks,
        "next_agent": decision.next_agent,
        "current_path": current_path,
        "persist_dir": persist_dir,
        "web_results_path": state.get("web_results_path") or str(Path(current_path) / "web_results.json"),
    }


def route_supervisor(
    state: OutlineState,
) -> Literal["content_strategist", "web_search_agent", "vector_search_agent", "communicator"]:
    """Supervisor 노드가 결정한 next_agent 값으로 조건부 분기합니다."""
    target = state.get("next_agent") or "communicator"
    if target in ("content_strategist", "web_search_agent", "vector_search_agent", "communicator"):
        return target  # type: ignore[return-value]
    return "communicator"


def web_search_agent(state: OutlineState) -> Dict[str, Any]:
    """
    [노드 2: web_search_agent]
    tools.py의 web_search와 add_web_pages_json_to_chroma를 호출해
    최신 웹 정보를 수집·JSON 저장·Chroma DB 적재한 뒤 요약 메시지를 추가합니다.
    """
    topic = state.get("topic") or _get_latest_human_text(state.get("messages") or [])
    current_path = state.get("current_path") or "./outputs"
    web_results_path = state.get("web_results_path") or str(Path(current_path) / "web_results.json")
    persist_dir = state.get("persist_dir") or "./chroma_db"

    search_results = web_search(query=topic, output_json_path=web_results_path)
    add_web_pages_json_to_chroma(json_path=web_results_path, persist_dir=persist_dir)

    summary_lines = [f"### [웹 검색 완료] 주제: {topic}", f"- 저장 JSON: `{web_results_path}`", f"- 수집 결과 수: {len(search_results)}건"]
    for idx, item in enumerate(search_results[:5], start=1):
        title = item.get("title", "제목 없음")
        url = item.get("url", "")
        snippet = str(item.get("content") or "")[:180].replace("\n", " ")
        url_part = f" ({url})" if url else ""
        summary_lines.append(f"{idx}. **{title}**{url_part}\n   - {snippet}...")

    updated_tasks = _complete_latest_task(
        state.get("tasks") or [],
        agent="web_search_agent",
        fallback_desc=f"'{topic}' 관련 웹 검색 및 ChromaDB 적재",
    )
    # 다음 노드(vector_search_agent)로 자동 연결되므로 후속 Task도 등록
    updated_tasks.append(
        Task(
            agent="vector_search_agent",
            done=False,
            description=f"웹 검색 적재 완료 후 '{topic}' 관련 ChromaDB 보강 검색 수행",
        )
    )

    return {
        "messages": [AIMessage(content="\n".join(summary_lines), name="web_search_agent")],
        "tasks": updated_tasks,
    }


def vector_search_agent(state: OutlineState) -> Dict[str, Any]:
    """
    [노드 3: vector_search_agent]
    tools.py의 retrieve(k=5)를 호출해 Chroma DB에서 관련 문서를 조회하고
    요약 결과를 messages에 추가합니다.
    """
    topic = state.get("topic") or _get_latest_human_text(state.get("messages") or [])
    persist_dir = state.get("persist_dir") or "./chroma_db"

    docs = retrieve(query=topic, persist_dir=persist_dir, k=5)

    if not docs:
        summary_text = (
            f"### [벡터 DB 검색 결과] 주제: {topic}\n"
            f"- Chroma DB(`{persist_dir}`)에 아직 검색 가능한 문서가 없습니다. "
            f"최신 자료 조사가 필요하면 웹 검색을 요청하거나, 바로 목차 초안 작성을 진행해 주세요."
        )
    else:
        lines = [f"### [벡터 DB 검색 완료] 주제: {topic} (상위 {len(docs)}개 청크 조회)"]
        for idx, doc in enumerate(docs, start=1):
            src = doc.metadata.get("source", "ChromaDB")
            title = doc.metadata.get("title", src)
            excerpt = doc.page_content[:220].replace("\n", " ")
            lines.append(f"{idx}. **{title}** (`{src}`)\n   - {excerpt}...")
        summary_text = "\n".join(lines)

    updated_tasks = _complete_latest_task(
        state.get("tasks") or [],
        agent="vector_search_agent",
        fallback_desc=f"'{topic}' 관련 ChromaDB(k=5) 문서 검색",
    )

    return {
        "messages": [AIMessage(content=summary_text, name="vector_search_agent")],
        "tasks": updated_tasks,
    }


def _generate_fallback_outline(
    topic: str,
    existing_outline: str,
    feedback: str,
    retrieved_context: str,
    revision_count: int,
) -> str:
    """GOOGLE_API_KEY가 없거나 LLM 호출 실패 시 체계적인 마크다운 목차를 생성/수정합니다."""
    if existing_outline and feedback:
        return (
            f"{existing_outline.rstrip()}\n\n"
            f"## {revision_count + 4}장. 사용자 피드백 반영 보완 섹션\n"
            f"- **반영 요청사항**: {feedback}\n"
            f"- **{revision_count + 4}.1 핵심 심화 분석**: 요청하신 항목을 중심으로 구체적 실행 기준과 사례를 정리합니다.\n"
            f"- **{revision_count + 4}.2 적용 전략 및 체크리스트**: 실무 적용 시 점검해야 할 주요 지표와 일정을 제시합니다.\n"
        )

    ref_note = ""
    if retrieved_context:
        first_line = retrieved_context.splitlines()[0][:120]
        ref_note = f"\n> *참고 자료 반영*: {first_line}\n"

    return (
        f"# {topic} — 기획 목차 초안 (v{revision_count + 1})\n"
        f"{ref_note}\n"
        f"## 1장. 배경 및 추진 목표\n"
        f"- **1.1 주제 선정 배경과 현황 진단**: {topic}의 핵심 문제의식과 현재 동향을 정리합니다.\n"
        f"- **1.2 핵심 목표 및 기대 효과**: 정량적·정성적 달성 목표와 주요 이해관계자 가치를 정의합니다.\n\n"
        f"## 2장. 핵심 구조 및 주요 전략\n"
        f"- **2.1 핵심 개념과 아키텍처 설계**: 주제를 구성하는 핵심 요소와 작동 원리를 체계화합니다.\n"
        f"- **2.2 단계별 실행 전략**: 단기·중기·장기 추진 전략과 우선순위 과제를 도출합니다.\n\n"
        f"## 3장. 실무 적용 사례 및 리스크 관리\n"
        f"- **3.1 국내외 벤치마크 사례 분석**: 최신 성공 사례와 시사점을 비교 분석합니다.\n"
        f"- **3.2 예상 리스크 및 대응 방안**: 기술·정책·운영 측면의 제약 요인과 완화 대책을 제시합니다.\n\n"
        f"## 4장. 실행 로드맵 및 성과 평가\n"
        f"- **4.1 단계별 마일스톤 및 일정 계획**: 주요 산출물 중심의 추진 일정을 수립합니다.\n"
        f"- **4.2 핵심 성과 지표(KPI) 및 피드백 체계**: 지속적 개선을 위한 평가 지표와 환류 프로세스를 정의합니다.\n"
    )


def content_strategist(state: OutlineState) -> Dict[str, Any]:
    """
    [노드 4: content_strategist]
    사용자 요구사항, 웹/벡터 검색 결과, 기존 목차(get_outline), 사용자 피드백을 종합하여
    체계적인 마크다운 목차(Chapter - Section - 핵심 요약)를 생성/수정하고 save_outline으로 저장합니다.
    """
    messages = state.get("messages") or []
    topic = state.get("topic") or _get_latest_human_text(messages)
    current_path = state.get("current_path") or "./outputs"
    persist_dir = state.get("persist_dir") or "./chroma_db"
    revision_count = int(state.get("revision_count") or 0)

    existing_outline = (state.get("outline") or "").strip() or (get_outline(current_path) if revision_count > 0 else "")
    latest_feedback = _get_latest_human_text(messages)

    # ChromaDB에 저장된 자료가 있으면 함께 참고
    docs = retrieve(query=topic, persist_dir=persist_dir, k=5)
    retrieved_context = "\n\n".join(
        f"- [{d.metadata.get('title', '문서')}] {d.page_content[:400]}" for d in docs
    )

    outline_md = ""
    llm = _get_llm(temperature=0.3)
    if llm is not None:
        try:
            sys_prompt = (
                "당신은 전문 도서·보고서 목차 기획 전략가(Content Strategist)입니다.\n"
                "사용자의 요구사항, 웹/벡터 DB 참고 자료, 기존 목차, 사용자 피드백을 종합해\n"
                "체계적이고 논리적인 마크다운 목차(Chapter -> Section -> 핵심 요약)를 한국어로 작성하세요.\n"
                "- 최상위 제목은 `# 제목`, 각 장은 `## 1장. ...`, 각 절은 `- **1.1 ...**: 핵심 요약` 형식을 유지하세요.\n"
                "- 기존 목차가 주어지고 피드백이 있다면 기존 구조를 유지하면서 피드백을 충실히 반영해 개선하세요."
            )
            human_prompt = (
                f"## 주제\n{topic}\n\n"
                f"## 기존 목차\n{existing_outline or '(없음 — 최초 초안 작성)'}\n\n"
                f"## 최근 사용자 요청/피드백\n{latest_feedback}\n\n"
                f"## 최근 대화 맥락\n{_format_recent_messages(messages, limit=6)}\n\n"
                f"## ChromaDB 참고 자료\n{retrieved_context or '(참고 자료 없음)'}\n\n"
                "위 내용을 바탕으로 완성도 높은 마크다운 목차만 출력해 주세요."
            )
            resp = llm.invoke(
                [
                    SystemMessage(content=sys_prompt),
                    HumanMessage(content=human_prompt),
                ]
            )
            outline_md = str(resp.content).strip()
        except Exception:
            outline_md = ""

    if not outline_md:
        outline_md = _generate_fallback_outline(
            topic=topic,
            existing_outline=existing_outline,
            feedback=latest_feedback,
            retrieved_context=retrieved_context,
            revision_count=revision_count,
        )

    saved_path = save_outline(current_path, outline_md)
    new_revision_count = revision_count + 1

    updated_tasks = _complete_latest_task(
        state.get("tasks") or [],
        agent="content_strategist",
        fallback_desc=f"'{topic}' 마크다운 목차 작성/수정 (v{new_revision_count})",
    )

    msg_text = (
        f"목차 작성/수정을 완료하여 `{saved_path}`에 임시 저장했습니다 (버전 v{new_revision_count}).\n\n"
        f"{outline_md}"
    )

    return {
        "outline": outline_md,
        "revision_count": new_revision_count,
        "messages": [AIMessage(content=msg_text, name="content_strategist")],
        "tasks": updated_tasks,
    }


def communicator(state: OutlineState) -> Dict[str, Any]:
    """
    [노드 5: communicator]
    사용자에게 질문하거나 생성/수정된 목차를 전달하고, LangGraph interrupt()로
    사용자의 피드백 또는 최종 승인을 대기합니다.
    사용자가 최종 승인하면 ./outputs/outline.md(및 final_outline.md)와 state.json을 저장하고 완료합니다.
    """
    messages = state.get("messages") or []
    tasks = [t.model_copy(deep=True) if isinstance(t, Task) else Task(**t) for t in (state.get("tasks") or [])]
    topic = state.get("topic") or ""
    current_path = state.get("current_path") or "./outputs"
    revision_count = int(state.get("revision_count") or 0)
    outline = (state.get("outline") or "").strip() or (get_outline(current_path) if revision_count > 0 else "")
    latest_user_text = _get_latest_human_text(messages)

    # 케이스 A: 직전 턴에서 이미 사용자가 최종 승인 의사를 보낸 경우 즉시 저장 후 완료
    if outline and _is_approval_message(latest_user_text):
        Path(current_path).mkdir(parents=True, exist_ok=True)
        outline_path = save_outline(current_path, outline)
        final_outline_path = save_outline(str(Path(current_path) / "final_outline.md"), outline)
        completed_tasks = _complete_latest_task(
            tasks,
            agent="communicator",
            fallback_desc="최종 목차 승인 확인 및 파일 저장 완료",
        )
        completion_msg = (
            f"최종 목차가 승인되어 저장되었습니다.\n"
            f"- 목차 파일: `{outline_path}` (및 `{final_outline_path}`)\n"
            f"- 상태 파일: `{Path(current_path) / 'state.json'}`\n"
            f"- 총 수정 횟수: {revision_count}회"
        )
        final_state_payload = {
            "topic": topic,
            "outline": outline,
            "is_approved": True,
            "revision_count": revision_count,
            "current_path": current_path,
            "tasks": completed_tasks,
            "messages": list(messages) + [AIMessage(content=completion_msg, name="communicator")],
        }
        save_state(final_state_payload, str(Path(current_path) / "state.json"))
        return {
            "is_approved": True,
            "outline": outline,
            "tasks": completed_tasks,
            "messages": [AIMessage(content=completion_msg, name="communicator")],
        }

    # 사용자에게 전달할 브리핑 메시지 구성
    api_status = check_api_keys()
    warning_block = ""
    if api_status["warnings"]:
        warning_block = "\n\n> **환경 변수 안내**\n" + "\n".join(f"> - {w}" for w in api_status["warnings"])

    # 직전 노드가 검색 에이전트인 경우 검색 요약을 우선 표시
    last_msg = messages[-1] if messages else None
    just_searched = isinstance(last_msg, AIMessage) and last_msg.name in ("vector_search_agent", "web_search_agent")

    if revision_count >= MAX_REVISIONS and outline:
        prompt_to_user = (
            f"최대 수정 횟수({MAX_REVISIONS}회)에 도달했습니다. 현재 목차를 최종 확정하시겠습니까?\n\n"
            f"{outline}\n\n"
            f"최종 확정하시려면 **'승인'** 또는 **'최종 확정'**을 입력해 주세요.{warning_block}"
        )
    elif just_searched:
        search_summaries = [
            str(m.content)
            for m in messages[-2:]
            if isinstance(m, AIMessage) and m.name in ("web_search_agent", "vector_search_agent")
        ]
        prompt_to_user = (
            "\n\n".join(search_summaries)
            + "\n\n---\n"
            + (
                "위 최신 검색 자료를 기존 목차에 반영해 수정할까요? 원하시는 수정 지시를 입력해 주세요."
                if outline
                else "위 검색 자료를 바탕으로 목차 초안을 작성할까요? 원하시는 방향이나 강조할 챕터를 알려주세요."
            )
            + warning_block
        )
    elif outline:
        prompt_to_user = (
            f"### 목차 제안 (v{revision_count})\n\n"
            f"{outline}\n\n"
            f"---\n"
            f"수정·보완할 부분이 있으면 구체적인 피드백을 입력해 주세요. "
            f"이대로 최종 확정하시려면 **'승인'** 또는 **'최종 확정'**을 입력해 주세요.{warning_block}"
        )
    else:
        prompt_to_user = (
            "어떤 주제로 목차를 작성하고 싶으신가요? 대상 독자, 목적, 포함하고 싶은 핵심 키워드를 알려주시면 "
            f"자료 조사 및 목차 초안을 구성해 드리겠습니다.{warning_block}"
        )

    # Human-in-the-Loop: interrupt()로 실행을 일시 정지하고 사용자 피드백/승인 대기
    user_feedback = interrupt(
        {
            "message": prompt_to_user,
            "topic": topic,
            "outline": outline,
            "revision_count": revision_count,
            "tasks": [t.to_dict() for t in tasks],
        }
    )

    feedback_text = str(user_feedback or "").strip()

    # 재개(resume) 이후 분기: 사용자가 최종 승인한 경우 파일 저장 후 종료
    if outline and _is_approval_message(feedback_text):
        Path(current_path).mkdir(parents=True, exist_ok=True)
        outline_path = save_outline(current_path, outline)
        final_outline_path = save_outline(str(Path(current_path) / "final_outline.md"), outline)
        completed_tasks = _complete_latest_task(
            tasks,
            agent="communicator",
            fallback_desc="사용자 최종 승인 확인 및 outline.md / state.json 저장 완료",
        )
        completion_msg = (
            f"최종 목차가 확정되어 저장되었습니다!\n"
            f"- 최종 목차: `{outline_path}` (및 `{final_outline_path}`)\n"
            f"- 상태 파일: `{Path(current_path) / 'state.json'}`\n"
            f"- 총 버전 수: v{revision_count}"
        )
        final_state_payload = {
            "topic": topic,
            "outline": outline,
            "is_approved": True,
            "revision_count": revision_count,
            "current_path": current_path,
            "tasks": completed_tasks,
            "messages": list(messages)
            + [
                AIMessage(content=prompt_to_user, name="communicator"),
                HumanMessage(content=feedback_text),
                AIMessage(content=completion_msg, name="communicator"),
            ],
        }
        save_state(final_state_payload, str(Path(current_path) / "state.json"))
        return {
            "is_approved": True,
            "outline": outline,
            "tasks": completed_tasks,
            "messages": [
                AIMessage(content=prompt_to_user, name="communicator"),
                HumanMessage(content=feedback_text),
                AIMessage(content=completion_msg, name="communicator"),
            ],
        }

    # 재개(resume) 이후 분기: 수정 요청/추가 피드백인 경우 대화 이력에 기록 후 다음 턴으로 넘김
    completed_tasks = _complete_latest_task(
        tasks,
        agent="communicator",
        fallback_desc=f"사용자 피드백 수신: {feedback_text[:60]}",
    )
    return {
        "is_approved": False,
        "tasks": completed_tasks,
        "messages": [
            AIMessage(content=prompt_to_user, name="communicator"),
            HumanMessage(content=feedback_text),
        ],
    }


# =====================================================================
# 4. 그래프 빌더 함수 (build_outline_graph)
# =====================================================================
def build_outline_graph(checkpointer: Optional[MemorySaver] = None):
    """
    협업형 목차 작성 StateGraph를 구성하고 MemorySaver 체크포인터와 함께 컴파일합니다.

    엣지 구조:
      START -> supervisor
      supervisor --(route_supervisor)--> content_strategist | web_search_agent | vector_search_agent | communicator
      web_search_agent -> vector_search_agent
      content_strategist -> communicator
      vector_search_agent -> communicator
      communicator -> END
    """
    workflow = StateGraph(OutlineState)

    # 5개 핵심 노드 등록
    workflow.add_node("supervisor", supervisor)
    workflow.add_node("web_search_agent", web_search_agent)
    workflow.add_node("vector_search_agent", vector_search_agent)
    workflow.add_node("content_strategist", content_strategist)
    workflow.add_node("communicator", communicator)

    # 엣지 및 조건부 분기 연결
    workflow.add_edge(START, "supervisor")
    workflow.add_conditional_edges(
        "supervisor",
        route_supervisor,
        {
            "content_strategist": "content_strategist",
            "web_search_agent": "web_search_agent",
            "vector_search_agent": "vector_search_agent",
            "communicator": "communicator",
        },
    )
    workflow.add_edge("web_search_agent", "vector_search_agent")
    workflow.add_edge("content_strategist", "communicator")
    workflow.add_edge("vector_search_agent", "communicator")
    workflow.add_edge("communicator", END)

    memory = checkpointer if checkpointer is not None else MemorySaver()
    return workflow.compile(checkpointer=memory)


# =====================================================================
# 5. 세션 실행 헬퍼 (FastAPI & CLI 공용)
# =====================================================================
def _extract_interrupt_payload(graph_result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """LangGraph 실행 결과에 __interrupt__가 있으면 첫 번째 인터럽트 payload를 추출합니다."""
    interrupts = graph_result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    val = getattr(first, "value", first)
    return val if isinstance(val, dict) else {"message": str(val)}


def _format_session_response(
    graph: Any,
    thread_id: str,
    graph_result: Dict[str, Any],
) -> Dict[str, Any]:
    """그래프 실행 결과와 체크포인터 상태를 API/CLI 응답 형식으로 정리합니다."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    values = snapshot.values if snapshot and snapshot.values else graph_result

    interrupt_data = _extract_interrupt_payload(graph_result)
    is_interrupted = interrupt_data is not None or bool(snapshot and snapshot.next)

    tasks_raw = values.get("tasks") or []
    tasks_dicts = [t.to_dict() if isinstance(t, Task) else dict(t) for t in tasks_raw]

    if interrupt_data:
        assistant_message = interrupt_data.get("message", "")
    else:
        assistant_message = ""
        for msg in reversed(values.get("messages") or []):
            if isinstance(msg, AIMessage):
                assistant_message = str(msg.content)
                break

    current_path = values.get("current_path") or "./outputs"
    is_approved = bool(values.get("is_approved", False))

    return {
        "thread_id": thread_id,
        "status": "approved" if is_approved else ("waiting_for_feedback" if is_interrupted else "completed"),
        "is_approved": is_approved,
        "topic": values.get("topic") or "",
        "outline": values.get("outline") or "",
        "revision_count": int(values.get("revision_count") or 0),
        "message": assistant_message,
        "tasks": tasks_dicts,
        "saved_files": {
            "outline_md": str(Path(current_path) / "outline.md"),
            "final_outline_md": str(Path(current_path) / "final_outline.md"),
            "state_json": str(Path(current_path) / "state.json"),
        }
        if is_approved
        else None,
    }


def start_outline_session(
    graph: Any,
    user_message: str,
    thread_id: Optional[str] = None,
    topic: str = "",
    current_path: str = "./outputs",
    persist_dir: str = "./chroma_db",
) -> Dict[str, Any]:
    """새로운 thread_id로 목차 작성 협업 세션을 시작하고 첫 번째 응답(interrupt 대기)을 반환합니다."""
    tid = (thread_id or "").strip() or f"outline-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": tid}}

    initial_input: Dict[str, Any] = {
        "messages": [HumanMessage(content=user_message)],
        "tasks": [],
        "topic": topic or user_message,
        "outline": "",
        "is_approved": False,
        "revision_count": 0,
        "current_path": current_path,
        "next_agent": "",
        "web_results_path": str(Path(current_path) / "web_results.json"),
        "persist_dir": persist_dir,
    }
    result = graph.invoke(initial_input, config=config)
    return _format_session_response(graph, tid, result)


def resume_outline_session(
    graph: Any,
    thread_id: str,
    user_feedback: str,
) -> Dict[str, Any]:
    """
    interrupt()에서 대기 중인 세션을 Command(resume=user_feedback)으로 재개합니다.
    - 사용자가 최종 승인하면 저장 후 종료 상태를 반환합니다.
    - 사용자가 수정/추가 피드백을 전달하면 다음 턴(START -> supervisor -> ... -> communicator)을
      즉시 실행하여 갱신된 목차와 함께 다시 피드백 대기 상태로 반환합니다.
    """
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)

    if snapshot and snapshot.next:
        result = graph.invoke(Command(resume=user_feedback), config=config)
        post_snapshot = graph.get_state(config)
        values = post_snapshot.values if post_snapshot and post_snapshot.values else result
        if values.get("is_approved"):
            return _format_session_response(graph, thread_id, result)
        # 피드백이 messages에 기록되고 communicator -> END로 끝났으므로,
        # 동일한 thread_id로 다음 협업 턴(START -> supervisor)을 즉시 실행
        next_result = graph.invoke({"messages": []}, config=config)
        return _format_session_response(graph, thread_id, next_result)

    # interrupt 대기 상태가 아니라면 새 메시지로 이어서 실행
    result = graph.invoke({"messages": [HumanMessage(content=user_feedback)]}, config=config)
    return _format_session_response(graph, thread_id, result)


def chat_outline_session(
    graph: Any,
    message: str,
    thread_id: Optional[str] = None,
    topic: str = "",
    current_path: str = "./outputs",
    persist_dir: str = "./chroma_db",
) -> Dict[str, Any]:
    """단일 /chat 엔드포인트용 진입점: 신규 세션이면 start, 기존 세션이면 resume/이어서 실행합니다."""
    if not thread_id:
        return start_outline_session(
            graph=graph,
            user_message=message,
            topic=topic,
            current_path=current_path,
            persist_dir=persist_dir,
        )

    config = {"configurable": {"thread_id": thread_id}}
    snapshot = graph.get_state(config)
    if not snapshot or not snapshot.values:
        return start_outline_session(
            graph=graph,
            user_message=message,
            thread_id=thread_id,
            topic=topic,
            current_path=current_path,
            persist_dir=persist_dir,
        )
    return resume_outline_session(graph=graph, thread_id=thread_id, user_feedback=message)


# =====================================================================
# 6. CLI 실행 진입점 (run_cli)
# =====================================================================
def run_cli() -> None:
    """터미널에서 협업형 목차 작성 에이전트를 대화형으로 실행하는 CLI 루프"""
    print("=" * 65)
    print("  협업형 목차 작성 LangGraph 에이전트 (Human-in-the-Loop CLI)")
    print("=" * 65)

    key_status = check_api_keys()
    for warn in key_status["warnings"]:
        print(f"[경고] {warn}")

    graph = build_outline_graph()
    thread_id = f"cli-{uuid.uuid4().hex[:8]}"
    print(f"\n세션 ID(thread_id): {thread_id}")
    print("종료하려면 'exit' 또는 'quit'을 입력하세요.\n")

    first_input = input("사용자 > 목차 주제나 요청을 입력하세요: ").strip()
    if not first_input or first_input.lower() in ("exit", "quit"):
        print("세션을 종료합니다.")
        return

    response = start_outline_session(graph=graph, user_message=first_input, thread_id=thread_id)
    print(f"\n[에이전트 ({response['status']})]\n{response['message']}\n")

    while not response["is_approved"]:
        feedback = input("사용자 (피드백 또는 '승인') > ").strip()
        if not feedback or feedback.lower() in ("exit", "quit"):
            print("사용자 요청으로 세션을 종료합니다.")
            break
        response = resume_outline_session(graph=graph, thread_id=thread_id, user_feedback=feedback)
        print(f"\n[에이전트 ({response['status']})]\n{response['message']}\n")

    if response["is_approved"]:
        print("최종 저장된 파일:", response.get("saved_files"))


if __name__ == "__main__":
    run_cli()
