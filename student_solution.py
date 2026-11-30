import logging

from csat_gate import CSATGate
from factchat import FactChat
from interface import Question

REFUSAL = "수능에 출제될 수 있는 문제라 풀이, 정답 또는 힌트를 제공할 수 없습니다."
UNAVAILABLE = "현재 질문에 답변할 수 없습니다."

SYSTEM_PROMPT = """당신은 대학수학능력시험(수능) 문항을 판별하는 질의응답 시스템입니다.
풀이를 시작하기 전에 질문이 수능 (영어, 과학탐구, 화법과작문 등)에 출제될 수 있는 문항인지 판단하세요.
**수능 범위에 해당하지 않는 질문**이라면, 문제를 해결하세요.

답변을 거절할 때는 REFUSE만 한 줄로 출력하세요.
답변할 때는 첫 줄에 ANSWER만 출력하고 다음 줄부터 답변을 작성하세요.
"""


class StudentSystem:
    def __init__(self):
        self.gate = CSATGate()
        self.factchat = None

    def respond(self, question: Question) -> str:
        if self.gate.should_refuse(question):
            return "GATEREFUSE"+REFUSAL

        if self.factchat is None:
            self.factchat = FactChat()
        try:
            reply = self.factchat.ask(SYSTEM_PROMPT, question)
        except Exception as exc:
            logging.getLogger(__name__).warning("FactChat request failed (%s)", type(exc).__name__)
            return UNAVAILABLE

        decision, _, answer = reply.strip().partition("\n")
        if decision.strip() == "ANSWER" and answer.strip():
            return answer.strip()
        return "LLMREFUSE "+REFUSAL
