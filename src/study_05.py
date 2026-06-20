import json
import os

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)
model_id = "gpt-5.4-nano"

# InMemorySaver 역할을 할 간단한 메모리(딕셔너리) 데이터 구조 생성
# 구조: { "thread_id": [messages_list] }
memory_store = {}

def get_agent_response(thread_id, user_content):
    """LangChain의 agent.invoke와 유사한 역할을 하는 함수"""
    
    # 해당 thread_id의 메시지 기록이 없으면 초기화
    if thread_id not in memory_store:
        memory_store[thread_id] = [
            {"role": "system", "content": "당신은 친절한 AI 어시스턴트입니다."}
        ]

    # 사용자의 새로운 메시지를 해당 스레드에 추가
    memory_store[thread_id].append({"role": "user", "content": user_content})

    response = client.chat.completions.create(
        model=model_id,
        messages=memory_store[thread_id],
    )

    ai_content = response.choices[0].message.content

    # 모델의 답변도 대화 기록(메모리)에 저장
    memory_store[thread_id].append({"role": "assistant", "content": ai_content})

    # 전체 메시지 기록을 반환
    return {"messages": memory_store[thread_id]}

try:
    result = get_agent_response("1", "안녕하세요. 저는 레브레카입니다.")
    print(result["messages"][-1]["content"])
    print()

    result = get_agent_response("1", "제 이름이 뭐라고 했죠?")
    print(result["messages"][-1]["content"])
    print()

    result = get_agent_response("1", "지금까지 무슨 얘기 나눴죠?")

    for i, msg in enumerate(result["messages"]):
        print(f"--- Message {i+1} ---")
        print(f"[{msg['role'].upper()}]: {msg['content']}")
        print()

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")