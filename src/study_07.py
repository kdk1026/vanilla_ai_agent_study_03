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

system_message = """
당신은 이메일 자동화 에이전트입니다. 
사용자의 요청을 수행하기 위해 [할 일 목록]을 관리하며 다음 단계를 엄격히 준수하세요.

1. **할 일 정의**: 요청을 받으면 수행해야 할 단계(메일 읽기, 요약 보고, 답장 전송)를 할 일 목록으로 구성합니다.
2. **순차 실행**:
    - 'read_email_tool'을 호출하여 최근 메일을 읽고 내용을 파악합니다.
    - 파악한 내용을 사용자에게 요약 보고합니다.
    - 'send_email_tool'을 호출하여 적절한 답장을 보냅니다.
3. **최종 보고**: 모든 작업이 끝나면 할 일 목록의 전체 진행 상황과 결과를 사용자에게 보고합니다.
"""

# 미들웨어 역할을 할 TodoList 상태 관리 클래스
class TodoListManager:
    def __init__(self):
        self.todo_list = []

    def update_todo(self, action: str, status: str):
        # 기존 할 일이 있으면 상태 업데이트, 없으면 추가
        for item in self.todo_list:
            if item["action"] == action:
                item["status"] = status
                return
        self.todo_list.append({"action": action, "status": status})

    def get_status_str(self) -> str:
        status_lines = ["[현재 할 일 목록 상태]"]
        for item in self.todo_list:
            icon = "✅" if item["status"] == "완료" else "⏳"
            status_lines.append(f"{icon} {item['action']}: {item['status']}")
        return "\n".join(status_lines)
    
def run_agent(user_prompt: str) -> List[dict[str, any]]:
    # 대화 기록 상태 관리
    message_history = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_prompt}
    ]

    todo_manager = TodoListManager()

    # 에이전트 ReAct 루프 (최대 5회 반복 제한으로 무한루프 방지)
    for _ in range(5):
        response = client.chat.completions.create(
            model=model_id,
            messages=message_history,
            tools=tools,
            tool_choice="auto",
        )

        response_message = response.choices[0].message
        message_history.append(response_message)

        # LLM이 텍스트로 답변한 내용이 있다면 출력
        if response_message.content:
            print(f"\n[LLM]: {response_message.content}")

        tool_calls = response_message.tool_calls

        # LLM이 함수 호출 없이 바로 답변을 준 경우, 루프 종료
        if not tool_calls:
            break

        for tool_call in tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)

            print(f"[Agent] 함수 호출 중: {function_name}({function_args})")

            # 미들웨어 작동 흉내: 도구 실행 전 Todo 상태 업데이트
            todo_manager.update_todo(function_name, "진행중")
            print(f"\n🔄 {todo_manager.get_status_str()}")

            if function_name == "read_email_tool":
                tool_output = read_email_tool(**function_args)
            elif function_name == "send_email_tool":
                tool_output = send_email_tool(**function_args)
            else:
                tool_output = "Error: Unknown function"

            print(f"🔌 도구 실행 결과: {tool_output}\n")

            # 도구 실행 완료 후 Todo 상태 업데이트
            todo_manager.update_todo(function_name, "완료")

            # 함수 실행 결과를 대화 기록에 추가
            message_history.append(
                {
                    "tool_call_id": tool_call.id,
                    "role": "tool",
                    "name": function_name,
                    "content": str(tool_output),
                }
            )

            # LLM에게 미들웨어 상태를 강제로 인지시키기 위해 메시지 슬쩍 끼워넣기
            message_history.append({
                "role": "system",
                "content": f"[시스템 공지] 현재 미들웨어 상태:\n{todo_manager.get_status_str()}"
            })

    return message_history

try:
    user_query = "온 메일 다 확인한 뒤 나한테 요약해 보고해. 그 다음 답장 작성해 회신 보내줘. 마지막으로 어떻게 보냈는지 보고하고."
    final_answer = run_agent(user_query)
    # print(f"최종 답변: {final_answer}")
    print(f"최종 답변: {final_answer[-1].content}")

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")