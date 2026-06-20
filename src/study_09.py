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

available_tools = {
    "send_email_tool": send_email_tool,
    "read_email_tool": read_email_tool
}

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

system_prompt = """
당신은 사용자의 이메일을 관리하는 스마트 개인 비서입니다. 
당신의 주된 목표는 사용자의 요청에 따라 수신함을 확인하고, 필요한 경우 답장을 작성하는 것입니다.

[작동 지침]
1. 이메일 조회: "메일 확인"과 같은 요청을 받으면 즉시 `read_email_tool`을 사용하여 정보를 가져오세요. 이 도구는 즉각적인 실행 권한이 부여되어 있습니다.
2. 이메일 전송: 메일을 보낼 때는 `send_email_tool`을 사용하되, 사용자에게 최종 승인을 받아야 함을 인지하고 내용을 정중하게 작성하세요.
3. 보고 스타일: 읽어온 메일 내용은 핵심 요약 위주로 간결하게 전달하세요.

현재 사용자의 요청에 따라 가장 적절한 도구를 호출하십시오.
"""

# 가상의 DB 또는 세션 저장소 (LangChain의 InMemorySaver 역할)
sessions_db: Dict[str, List[dict]] = {}

def get_or_create_session(thread_id: str) -> List[dict]:
    """thread_id에 해당하는 대화 기록을 가져오거나, 없으면 새로 초기화합니다."""
    if thread_id not in sessions_db:
        # 새로운 스레드라면 시스템 프롬프트를 넣어 초기화
        sessions_db[thread_id] = [{"role": "system", "content": system_prompt}]
    return sessions_db[thread_id]

def run_agent(thread_id: str, user_prompt: str) -> List[dict[str, any]]:
    message_history = get_or_create_session(thread_id)

    message_history.append({"role": "user", "content": user_prompt})

    while True:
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
            print(f"\n[{thread_id} - LLM]: {response_message.content}")

        tool_calls = response_message.tool_calls

        if not tool_calls:
            break

        for tool_call in tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)

            print(
                f"[{thread_id} - Agent] 함수 호출 중: {function_name}({function_args})"
            )

            if function_name == "read_email_tool":
                tool_output = available_tools[function_name](**function_args)
            elif function_name == "send_email_tool":
                print(
                    f"⚠️ [{thread_id} - 승인 대기] 이메일 전송은 사용자의 승인이 필요합니다."
                )
                user_decision = (
                    input("수행할 작업을 선택하세요 (approve / edit / reject): ")
                    .strip()
                    .lower()
                )

                if user_decision == "reject":
                    tool_output = "❌ 사용자가 이메일 전송을 거절했습니다."
                elif user_decision == "edit":
                    new_body = input("수정할 본문 내용을 입력하세요: ")
                    function_args["body"] = new_body

                    tool_output = available_tools[function_name](**function_args)
                else:  # approve
                    tool_output = available_tools[function_name](**function_args)
            else:
                tool_output = "Error: Unknown function"

            print(f"🔌 [{thread_id} - 도구 실행 결과]: {tool_output}\n")

            # 함수 실행 결과를 대화 기록에 추가
            message_history.append(
                {
                    "tool_call_id": tool_call.id,
                    "role": "tool",
                    "name": function_name,
                    "content": json.dumps(tool_output, ensure_ascii=False),
                }
            )

    return message_history

try:
    USER_A_THREAD = "HIL-b"

    # user_query = "교수님한테 내일 찾아뵙겠다는 메일 작성해서 보내줘."
    user_query = """
    다음 정보를 바탕으로 교수님께 드릴 방문 요청 메일을 작성해줘.

    - 교수님 이메일 주소: yhlee@university.ac.kr
    - 교수님 성함: 김철수 교수님
    - 내 정보: 컴퓨터공학과 20211234 홍길동
    - 방문 목적: 졸업 논문 주제 선정 및 연구 방향성에 대한 조언 부탁
    - 방문 희망 시간: 2026-02-09(내일) 오후 2시 ~ 4시 사이
    - 특이사항: 교수님 연구실로 직접 찾아뵙고자 함
    - 내 이메일 : daekwang1026@gmail.com

    정중하고 격식 있는 문체로 작성해줘.
    """

    final_answer = run_agent(USER_A_THREAD, user_query)
    # print(f"최종 답변: {final_answer}")
    print(f"최종 답변: {final_answer[-1].content}\n")

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")