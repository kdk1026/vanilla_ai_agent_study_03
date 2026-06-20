import json
import os

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)
model_id = "gpt-5.4-nano"

def add(a: int, b: int) -> int:
    return a + b

def multiply(a: int, b: int) -> int:
    return a * b

def divide(a: int, b: int) -> int:
    return a / b

FIRST_INT = "First int"
SECOND_INT = "Second int"

# LLM에게 넘겨줄 도구(Tool)의 JSON 스키마 정의
tools = [
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "`a`와 `b` 덧셈.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer", "description": FIRST_INT},
                    "b": {"type": "integer", "description": SECOND_INT}
                },
                "required": ["a", "b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "multiply",
            "description": "`a`와 `b` 곱셈.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer", "description": FIRST_INT},
                    "b": {"type": "integer", "description": SECOND_INT}
                },
                "required": ["a", "b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "divide",
            "description": "`a`와 `b` 나눗셈.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer", "description": FIRST_INT},
                    "b": {"type": "integer", "description": SECOND_INT}
                },
                "required": ["a", "b"],
            },
        },
    },
]

# 사용할 실제 함수들을 매핑해 가질 딕셔너리
available_functions = {
    "add": add,
    "multiply": multiply,
    "divide": divide
}

# 대화 기록 관리
messages = [
    {
        "role": "system",
        "content": "당신은 유능한 수학 선생님입니다. 사칙 연산 요청 시 모든 단계에서 Tool을 이용하시오."
    },
    {
        "role": "user",
        "content": "42 + 3 * 23은 뭔가요?"
    }
]

def run_agent(messages):
    try:
        while True:
            # 처음 요청하거나 중간 계산 단계일 때는 'required'로 도구 사용을 강제합니다.
            # 단, 계산이 끝나고 최종 답변을 해야 할 때는 모델이 말을 할 수 있도록 'auto'나 'none'으로 바꿔주어야 합니다.

            # 마지막 메시지가 'tool' 결과물이라면, 모델이 판단하게 하거나 답변을 유도합니다.
            current_tool_choice = "auto" if messages[-1].get("role") == "tool" else "required"

            response = client.chat.completions.create(
                model=model_id,
                messages=messages,
                tools=tools,
                tool_choice=current_tool_choice,
            )
            
            response_message = response.choices[0].message
            tool_calls = response_message.tool_calls

            # LLM이 함수 호출 없이 바로 답변을 준 경우, 루프 종료
            if not tool_calls:
                messages.append(response_message)
                break

            # LLM이 도구 호출을 요청한 경우
            # LLM의 '호출 요구 응답'도 대화 기록에 추가
            messages.append(response_message)

            for tool_call in tool_calls:
                function_name = tool_call.function.name
                function_to_call = available_functions[function_name]
                function_args = json.loads(tool_call.function.arguments)

                print(f"[Agent] 함수 호출 중: {function_name}({function_args.get('a')}, {function_args.get('b')})")
                tool_output = function_to_call(**function_args)

                # 함수 실행 결과를 대화 기록에 추가
                messages.append(
                    {
                        "tool_call_id": tool_call.id,
                        "role": "tool",
                        "name": function_name,
                        "content": str(tool_output),
                    }
                )

        return messages[-1].content

    except RateLimitError as e:
        print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
    except Exception as e:
        print(f"오류 발생: {e}")

final_answer = run_agent(messages)
print(f"최종 답변: {final_answer}")