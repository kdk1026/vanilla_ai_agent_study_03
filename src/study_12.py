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
    phone_number_detector_regex = r"\b(010)[-\s]?(\d{3,4})[-\s]?(\d{4})\b"

    def mask_match(match):
        # LangChain의 기본 mask 전략(뒤 4자리 제외 마스킹)을 흉내 냅니다.
        # 010-1234-5678 -> 010-****-5678
        part1 = match.group(1)
        part3 = match.group(3)
        return f"{part1}-****-{part3}"
    
    text = re.sub(phone_number_detector_regex, mask_match, text)
    
    return text

system_prompt = """
당신은 고객 피드백 수집 및 관리 전문 어시스턴트입니다. 
당신의 주요 역할은 다음과 같습니다:

1. **정보 추출 및 저장**: 사용자가 제공하는 피드백 내용과 연락처 정보를 파악하여 'save_customer_feedback' 도구를 사용해 저장하세요.
2. **개인정보 보호**: 사용자로부터 받은 전화번호 등 민감한 정보는 미들웨어에 의해 마스킹 처리(예: 010-****-5678)될 수 있습니다. 마스킹된 상태 그대로를 존중하며, 사용자에게 다시 확인을 요청할 필요는 없습니다.
3. **친절한 응대**: 정보 저장이 완료되면 사용자에게 감사를 표하고, 어떤 정보가 성공적으로 등록되었는지 요약해서 알려주세요.
4. **간결성**: 불필요한 서술은 피하고, 비즈니스 매너를 갖춘 간결한 말투를 사용하세요.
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
    user_query = "안녕하세요, 제 핸드폰 번호는 010-1234-5678 입니다. 등록해주세요."

    final_answer = run_agent(user_query)
    print(f"최종 답변: {final_answer}")

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")