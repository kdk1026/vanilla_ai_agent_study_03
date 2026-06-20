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
                    "location": {
                        "type": "string",
                        "description": "날씨를 조회할 도시 또는 지역 이름 (예: 서울, 도쿄)",
                    }
                },
                "required": ["location"],
            },
        },
    }
]

# 사용할 실제 함수들을 매핑해 가질 딕셔너리
available_functions = {
    "get_weather": get_weather
}

# 대화 기록 관리
messages = [
    {
        "role": "user",
        "content": "서울 날씨 어때요?"
    }
]

def run_agent(messages):
    try:
        while True:
            response = client.chat.completions.create(
                model=model_id,
                messages=messages,
                tools=tools,
                tool_choice="auto",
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

                print(f"[Agent] 함수 호출 중: {function_name}({function_args})")
                tool_output = function_to_call(**function_args)

                # 함수 실행 결과를 대화 기록에 추가
                messages.append(
                    {
                        "tool_call_id": tool_call.id,
                        "role": "tool",
                        "name": function_name,
                        "content": tool_output,
                    }
                )

        return messages[-1].content

    except RateLimitError as e:
        print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
    except Exception as e:
        print(f"오류 발생: {e}")

final_answer = run_agent(messages)
print(f"최종 답변: {final_answer}")