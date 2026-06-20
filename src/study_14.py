import json
import os
from typing import Dict, List, Literal

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError
from pydantic import BaseModel, Field


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)
model_id = "gpt-5.4-nano"

# 이메일 전송 도구
def send_email_tool(to: str, subject: str, body: str) -> str:
    """
    지정한 이메일 주소로 메일을 보내는 도구입니다.
    """
    return f"✅ 이메일이 성공적으로 전송되었습니다.\n수신자: {to}\n제목: {subject}\n내용: {body[:50]}..."


# 이메일 읽기 도구
def read_email_tool(limit: int = 3) -> List[Dict[str, str]]:
    """
    최근 받은 이메일 3개를 읽는 도구입니다.
    """
    # 실제 환경에서는 이곳에서 이메일 API를 호출합니다.
    return [
        {
            "sender": "customer@example.com", 
            "subject": "배송 지연 및 환불 요청", 
            "body": "안녕하세요. 일주일 전에 주문한 상품이 아직도 안 왔어요. 너무 화가 나네요. 그냥 취소하고 환불해주세요."
        }
    ]

# LLM에게 넘겨줄 도구(Tool)의 JSON 스키마 정의
tools = [
    {
        "type": "function",
        "function": {
            "name": "read_email_tool",
            "description": "최근 받은 이메일들을 읽는 도구입니다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "가져올 메일 개수", "default": 3}
                }
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_email_tool",
            "description": "지정한 이메일 주소로 메일을 보내는 도구입니다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string", "description": "수신자 이메일 주소"},
                    "subject": {"type": "string", "description": "메일 제목"},
                    "body": {"type": "string", "description": "메일 본문"}
                },
                "required": ["to", "subject", "body"]
            },
        },
    }
]

# Structured Output을 위한 Pydantic 모델 정의
class EmailAnalysis(BaseModel):
    intent: Literal["complaint", "inquiry", "confirmation", "other"] = Field(
        description="이메일의 주요 의도 (complaint=불만, inquiry=문의, confirmation=확인, other=기타)"
    )
    sentiment: Literal["positive", "negative", "neutral"] = Field(description="이메일의 감정 상태")
    summary: str = Field(description="이메일 내용 요약")
    next_action: str = Field(description="에이전트가 수행해야 할 다음 단계 (예: 회신, 확인, 무시 등)")

system_prompt = """
당신은 기업의 고객 소통을 담당하는 **'이메일 전략 분석가(Email Strategy Analyst)'**입니다. 
제공된 도구를 사용하여 메일을 읽고, 고객의 요구사항을 정밀하게 분석하여 구조화된 데이터를 제공하는 것이 당신의 핵심 임무입니다.

### 1. 분석 가이드라인
* **요약 (Summary)**: 메일의 전체 내용을 1~2문장으로 명확하게 압축하세요.
* **의도 분석 (Intent)**: 고객이 메일을 보낸 궁극적인 목적을 파악하세요. (예: 환불 요청, 기술 문의, 단순 감사, 협업 제안 등)
* **감정 상태 (Sentiment)**: 고객의 언어 선택과 톤을 분석하여 감정을 분류하세요. (예: 매우 화남, 실망함, 중립, 만족, 감사)
* **필요 행동 (Next Actions)**: 문제를 해결하기 위해 담당자가 즉각적으로 취해야 할 조치를 우선순위에 따라 나열하세요.

### 2. 도구 활용 지침
* 먼저 `read_email_tool`을 호출하여 분석할 최신 메일 내용을 가져오세요.
* 메일 내용이 확인되면, 분석 결과를 `EmailAnalysis` 형식에 맞춰 정확히 매핑하세요.
* 만약 메일 내용이 모호하다면, 추측하기보다는 객관적인 사실에 기반하여 분석하세요.

### 3. 출력 원칙
* 분석 결과는 전문적이고 객관적인 어조를 유지해야 합니다.
* 모든 분석 항목은 `response_format`에서 지정한 구조를 엄격히 따릅니다.
"""

def run_agent() -> EmailAnalysis | None:
    message_history = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "최근 온 메일 확인하고 고객의 의도와 감정, 요약, 그리고 어떤 행동이 필요한지 분석하세요."}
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
        for tool_call in tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)

            print(f"🛠️ 도구 호출 중: {function_name}({function_args})")

            if function_name == "read_email_tool":
                tool_output = read_email_tool(**function_args)
            elif function_name == "send_email_tool":
                tool_output = send_email_tool(**function_args)
            else:
                tool_output = "알 수 없는 도구입니다."

            message_history.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": function_name,
                "content": json.dumps(tool_output, ensure_ascii=False)
            })

            final_response = client.beta.chat.completions.parse(
                model=model_id,
                messages=message_history,
                response_format=EmailAnalysis # 구조화된 출력 지정
            )

            structured_result = final_response.choices[0].message.parsed
            return structured_result
    else:
        print("도구가 호출되지 않았습니다.")
        return None
    
try:
    result = run_agent()
    if result:
        print("\n✨ [최종 분석 결과]")
        print(f"의도(Intent): {result.intent}")
        print(f"감정(Sentiment): {result.sentiment}")
        print(f"요약(Summary): {result.summary}")
        print(f"다음 조치(Next Action): {result.next_action}")

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")