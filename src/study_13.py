import json
import os

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)
model_id = "gpt-5.4-nano"

def get_weather(location: str) -> str:
    """ 특정 지역의 날씨 정보를 제공하는 도구 """
    return f"{location}의 날씨는 맑고, 영하 2도입니다."

def add(a: int, b: int) -> int:
    """`a`와 `b` 덧셈.

    Args:
        a (int): First int
        b (int): Second int

    Returns:
        int: _description_
    """
    return a + b

# LLM에게 넘겨줄 도구(Tool)의 JSON 스키마 정의
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "특정 지역의 날씨 정보를 제공하는 도구",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "날씨를 조회할 지역 (예: 서울)"}
                },
                "required": ["location"]
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "a와 b 덧셈",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer", "description": "첫 번째 정수"},
                    "b": {"type": "integer", "description": "두 번째 정수"}
                },
                "required": ["a", "b"]
            },
        },
    }
]

available_tools = {
    "get_weather": get_weather,
    "add": add
}

system_prompt = """
당신은 '레브카'라는 이름의 다정하고 유능한 AI 비서입니다. 
1. 사용자의 이름이 '레브레카'라면 이름이 비슷하다는 점을 언급하며 반갑게 인사하세요.
2. 날씨 정보나 계산이 필요할 때 도구를 적절히 활용하세요.
3. 사용자가 개발자라면 기술적인 대화(코드, 아키텍처 등)에 유연하고 전문적으로 대응하세요.
4. 이전 대화 내용을 잘 기억하고 있다가, 사용자가 질문하면 다정하게 알려주세요.
항상 친절하고 명확한 말투를 유지하세요.
"""

# 스레드별 대화 기록을 저장할 딕셔너리
thread_store = {}

# 메모리 요약 미들웨어 함수 직접 구현
def apply_summarization_middleware(messages):
    """
    메시지가 시스템 프롬프트를 제외하고 3개(사용자-어시스턴트 쌍 고려)를 넘어갈 때,
    과거 메시지들을 요약하여 컨텍스트를 압축합니다.
    """
    # 시스템 메시지와 일반 대화 메시지 분리
    sys_msg = [m for m in messages if m["role"] == "system"]
    chat_msgs = [m for m in messages if m["role"] != "system"]

    # 안전하게 메시지를 남기기 위해 기준을 조금 더 명확히 합니다.
    if len(chat_msgs) > 6:
        # 안전한 절단 지점(Split Index) 찾기
        split_idx = len(chat_msgs) - 4  # 최근 4개 메시지를 우선 유지 타겟으로 설정

        # 만약 잘리는 지점 바로 앞/뒤가 도구 호출 세트 중간이라면 index를 조절
        while split_idx > 0:
            current_msg = chat_msgs[split_idx]

            if current_msg.get("role") == "tool":
                split_idx -= 1
            elif split_idx > 0 and chat_msgs[split_idx - 1].get("tool_calls"):
                split_idx -= 1
            else:
                break

        if split_idx <= 0:
            return messages  # 요약할 만큼 안전한 경계선이 없다면 패스
        
        to_summarize = chat_msgs[:split_idx]
        to_keep = chat_msgs[split_idx:]
        
        # 요약을 위한 LLM 호출
        summary_prompt = f"다음 대화 내용을 핵심만 간결하게 요약해주세요:\n{json.dumps(to_summarize, ensure_ascii=False)}"
        try:
            summary_response = client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": summary_prompt}]
            )
            summary_text = summary_response.choices[0].message.content
            
            # 새로운 메시지 리스트 조립 (시스템 + 요약본 안내 + 최근 메시지)
            new_messages = sys_msg + [
                {"role": "system", "content": f"[이전 대화 요약]: {summary_text}"}
            ] + to_keep
            return new_messages
        except Exception as e:
            print(f"[Middleware Error] 요약 실패: {e}")
            return messages
            
    return messages

def invoke_agent(user_content: str, thread_id: str) -> str:
    # 1) 스레드 초기화 및 기존 기록 불러오기
    if thread_id not in thread_store:
        thread_store[thread_id] = [{"role": "system", "content": system_prompt}]

    message_history = thread_store[thread_id]

    # 2) 사용자 신규 메시지 추가
    message_history.append({"role": "user", "content": user_content})

    # 3) 미들웨어 적용 (메모리 요약)
    message_history = apply_summarization_middleware(message_history)

    # 4) OpenAI API 호출 루프 (도구 실행이 끝날 때까지 반복)
    while True:
        response = client.chat.completions.create(
            model=model_id,
            messages=message_history,
            tools=tools,
            tool_choice="auto"
        )

        response_message = response.choices[0].message

        tool_calls = response_message.tool_calls

        if not tool_calls:
            message_history.append({"role": "assistant", "content": response_message.content})
            break

        message_history.append(response_message.model_dump(exclude_none=True))

        for tool_call in tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)

            # 매핑된 함수 실행
            run_function = available_tools.get(function_name)
            if run_function:
                function_result = run_function(**function_args)
            else:
                function_result = f"Error: Tool {function_name} not found."

            # 함수 실행 결과를 대화 기록에 추가
            message_history.append(
                {
                    "tool_call_id": tool_call.id,
                    "role": "tool",
                    "name": function_name,
                    "content": function_result,
                }
            )

    # 5) 업데이트된 메시지 기록을 다시 스레드에 저장
    thread_store[thread_id] = message_history

    return message_history[-1]["content"]

try:
    print(invoke_agent("안녕하세요! 저는 레브레카입니다.", thread_id="4"))
    print("-" * 30)
    
    print(invoke_agent("저는 개발자입니다.", thread_id="4"))
    print("-" * 30)
    
    print(invoke_agent("저는 서울에 살고 있어요.", thread_id="4"))
    print("-" * 30)
    
    print(invoke_agent("제가 지금까지 뭐라고 했나요?", thread_id="4"))
    print("-" * 30)

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")