"""
협업형 목차 작성 LangGraph 에이전트 - 데이터 모델 모듈 (models.py)

Pydantic BaseModel 기반 Task 모델을 정의하여
각 에이전트의 작업 진행 이력, 완료 여부, 완료 시각 및 JSON 직렬화를 관리합니다.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field

AgentName = Literal[
    "content_strategist",
    "communicator",
    "vector_search_agent",
    "web_search_agent",
]


class Task(BaseModel):
    """협업 에이전트의 개별 작업(Task) 추적 모델"""

    agent: AgentName = Field(
        ...,
        description="작업을 수행하는 에이전트 종류",
    )
    done: bool = Field(
        default=False,
        description="해당 작업의 완료 여부",
    )
    description: str = Field(
        ...,
        description="해당 Task가 어떤 종류의 작업인지 구체적 설명",
    )
    done_at: Optional[str] = Field(
        default=None,
        description="작업이 종료된 시각 (ISO 8601 포맷 문자열)",
    )

    def mark_done(self) -> "Task":
        """작업을 완료 상태로 표시하고 현재 UTC ISO 8601 시각을 기록합니다."""
        self.done = True
        self.done_at = datetime.now(timezone.utc).isoformat()
        return self

    def to_dict(self) -> Dict[str, Any]:
        """Task 객체를 JSON 파일 저장용 딕셔너리로 변환합니다."""
        return {
            "agent": self.agent,
            "done": self.done,
            "description": self.description,
            "done_at": self.done_at,
        }


if __name__ == "__main__":
    sample_task = Task(
        agent="content_strategist",
        description="서울시 2040 도시계획 목차 초안 작성",
    )
    sample_task.mark_done()
    print(sample_task.to_dict())
