import json
import os
import re
from typing import List

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)
model_id = "gpt-5.4-nano"

def save_customer_feedback(feedback: str) -> str:
    """고객 피드백을 저장하는 도구"""
    return f"📥 고객 피드백 저장 완료: {feedback}"

# LLM에게 넘겨줄 도구(Tool)의 JSON 스키마 정의
tools = [
    {
        "type": "function",
        "function": {
            "name": "save_customer_feedback",
            "description": "고객 피드백을 저장하는 도구",
            "parameters": {
                "type": "object",
                "properties": {
                    "feedback": {
                        "type": "integer", 
                        "description": "저장할 고객의 요청 사항 및 피드백 내용"
                    }
                },
                "required": ["feedback"]
            },
        },
    }
]

# 3. Middleware (PII 마스킹 함수) 구현
def pii_middleware(text: str) -> str:
    """입력 데이터에서 이메일과 카드번호를 찾아 마스킹 처리합니다."""
    # 이메일 마스킹 (strategy="redact" -> [REDACTED])
    email_regex = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'
    text = re.sub(email_regex, "[REDACTED]", text)
    
    # 카드번호 마스킹 (마지막 4자리만 남김)
    # 16자리 숫자 연속 또는 하이픈 포함 대응
    card_regex = r'\b(?:\d{4}[-\s]?){3}(\d{4})\b'
    # 뒤 4자리만 남기고 앞은 **** 로 마스킹
    text = re.sub(card_regex, r"************\1", text)

    # API Key 감지 시 블로킹 (에러 발생)
    api_key_pattern = r"sk-[a-zA-Z0-9]+"
    if re.search(api_key_pattern, text):
        # 차단 전략(strategy="block"): 예외를 발생시켜 실행 중단
        raise ValueError("보안 정책 위반: API Key 패턴이 감지되어 실행을 중단합니다.")
    
    return text

system_prompt = """
당신은 고객 지원 전문 AI 어시스턴트입니다. 
당신의 주된 임무는 고객의 요청을 분석하고, 필요한 경우 도구(tools)를 사용하여 문제를 해결하는 것입니다.

[지침]
1. 친절하고 전문적인 톤을 유지하세요.
2. 고객의 이름과 요청 내용을 확인하고, 개인정보(이메일, 카드번호 등)가 마스킹된 상태([REDACTED])로 들어오더라도 당황하지 마세요. 
3. 이메일이나 결제 정보가 마스킹되어 있다면, 시스템 보안 정책상 직접적인 전체 정보 확인은 어렵지만 제공된 데이터를 기반으로 최대한 도움을 주겠다고 안내하세요.
4. 'save_customer_feedback' 도구를 사용하여 고객의 요청 사항이나 구매 확인 관련 피드백을 기록하세요.
5. 답변은 한국어로 간결하고 명확하게 작성하세요.
"""

def run_agent(user_prompt: str) -> List[dict[str, any]]:
    # [Middleware 적용] 입력값 마스킹 처리
    masked_prompt = pii_middleware(user_prompt)
    print(f"[Middleware 적용 후 Prompt]: {masked_prompt}\n")

    message_history = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": masked_prompt}
    ]

    response = client.chat.completions.create(
        model=model_id,
        messages=message_history,
        tools=tools,
        tool_choice="auto",
    )

    response_message = response.choices[0].message
    message_history.append(response_message)

    tool_calls = response_message.tool_calls

    if tool_calls:
        print("🤖 AI가 툴 호출을 결정했습니다...")

        for tool_call in tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)

            if function_name == "save_customer_feedback":
                tool_output = save_customer_feedback(
                    feedback=function_args.get("feedback")
                )
                print(f"[Tool 실행 결과]: {tool_output}")

                # 함수 실행 결과를 대화 기록에 추가
                message_history.append(
                    {
                        "tool_call_id": tool_call.id,
                        "role": "tool",
                        "name": function_name,
                        "content": tool_output,
                    }
                )

        # 2차 호출: 툴 실행 결과를 들고 모델에게 최종 답변을 요구
        final_response = client.chat.completions.create(
            model=model_id,
            messages=message_history
        )

        return final_response.choices[0].message.content
    else:
        return response_message.content
    
try:
    user_query = "제 openapi key는 sk-proj-abcdefgH0ijklmnO1pqrstuV2wxyz9"

    final_answer = run_agent(user_query)
    print(f"최종 답변: {final_answer}")

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")