import json
import os
from typing import Dict, List

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError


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
    return [
        {"sender": "test@example.com", "subject": "Test", "body": "Content"}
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
                    "limit": {
                        "type": "integer", 
                        "description": "가져올 메일의 개수",
                        "default": 3
                    }
                },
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
                    "subject": {"type": "string", "description": "이메일 제목"},
                    "body": {"type": "string", "description": "이메일 내용"},
                },
                "required": ["to", "subject", "body"],
            },
        },
    },
]

# 시스템 메시지 및 대화 기록 설정
system_message = """
당신은 이메일 자동화 에이전트입니다. 
사용자의 요청을 수행하기 위해 반드시 다음 순서를 지키세요:
1. read_email_tool을 사용하여 최근 메일을 읽습니다.
2. 읽어온 메일의 발신자와 내용을 파악합니다.
3. 파악한 내용을 바탕으로 send_email_tool을 호출하여 답장을 보냅니다.
"""

message_history = [
    {"role": "system", "content": system_message},
    {"role": "user", "content": "최근 온 메일 확인하고 알아서 답장해줘."},
]

try:
    while True:
        response = client.chat.completions.create(
            model=model_id,
            messages=message_history,
            tools=tools,
            tool_choice="auto",
        )

        response_message = response.choices[0].message
        message_history.append(response_message)

        tool_calls = response_message.tool_calls

        # LLM이 함수 호출 없이 바로 답변을 준 경우, 루프 종료
        if not tool_calls:
            print(f"최종 답변: {response_message.content}")
            break

        for tool_call in tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)

            print(f"[Agent] 함수 호출 중: {function_name}({function_args})")

            if function_name == "read_email_tool":
                tool_output = read_email_tool(**function_args)
            elif function_name == "send_email_tool":
                tool_output = send_email_tool(**function_args)
            else:
                tool_output = "Error: Unknown function"

            print(f"🔌 도구 실행 결과: {tool_output}\n")

            # 함수 실행 결과를 대화 기록에 추가
            message_history.append(
                {
                    "tool_call_id": tool_call.id,
                    "role": "tool",
                    "name": function_name,
                    "content": json.dumps(tool_output, ensure_ascii=False),
                }
            )

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")