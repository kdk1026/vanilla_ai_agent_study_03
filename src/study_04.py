import json
import os
from turtle import mode
from typing import Any, Dict, List, Optional, TypedDict
from pydantic import BaseModel

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError
import requests


load_dotenv()

openai_api_key = os.getenv('OPENAI_API_KEY')

client = OpenAI(api_key=openai_api_key)
model_id = "gpt-5.4-nano"

# 도서 정보 타입 정의
class BookInfo(TypedDict):
    rank: int
    title: str
    author: str
    publisher: str
    pubDate: str
    price: int
    link: str

def get_aladin_bestseller_top10() -> Optional[List[BookInfo]]:
    """
    알라딘 API를 사용하여 베스트셀러 Top 10 정보를 가져옵니다.
    
    Returns:
        Optional[List[BookInfo]]: 도서 정보 리스트 (실패 시 None)
    """
    url: str = "http://www.aladin.co.kr/ttb/api/ItemList.aspx"
    aladin_api_key = os.getenv('ALADIN_API_KEY')
    
    params: Dict[str, Any] = {
        'ttbkey': aladin_api_key,
        'QueryType': 'Bestseller',
        'MaxResults': 10,
        'start': 1,
        'SearchTarget': 'Book',
        'output': 'js',
        'Version': '20131101'
    }

    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        
        data: Dict[str, Any] = response.json()
        items: List[Dict[str, Any]] = data.get('item', [])
        
        bestsellers: List[BookInfo] = []
        for item in items:
            book: BookInfo = {
                'rank': int(item.get('bestRank', 0)),
                'title': str(item.get('title', '')),
                'author': str(item.get('author', '')),
                'publisher': str(item.get('publisher', '')),
                'pubDate': str(item.get('pubDate', '')),
                'price': int(item.get('priceSales', 0)),
                'link': str(item.get('link', ''))
            }
            bestsellers.append(book)
            
        return bestsellers

    except Exception as e:
        print(f"오류 발생: {e}")
        return None
    
class EmptyArgs(BaseModel):
    model_config = {"extra": "forbid"}

available_tools = {
    "get_aladin_bestseller_top10": get_aladin_bestseller_top10
}

# LLM에게 넘겨줄 도구(Tool)의 JSON 스키마 정의
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_aladin_bestseller_top10",
            "description": "알라딘 API를 사용하여 현재 기준 베스트셀러 Top 10 도서 목록을 가져옵니다.",
            "parameters": EmptyArgs.model_json_schema(),
            "strict": True # 모델이 스키마를 정확히 따르도록 강제
        },
    }
]

# 대화 기록 관리
messages = [
    {
        "role": "user",
        "content": "현재 알라딘에서 베스트셀러 Top10 뭐야?"
    }
]

try:
    response = client.chat.completions.create(
        model=model_id,
        messages=messages,
        tools=tools
    )
    
    response_message = response.choices[0].message
    messages.append(response_message)

    tool_calls = response_message.tool_calls

    # 함수 호출이 필요 없다고 판단한 경우 바로 출력
    if not tool_calls:
        print(response_message.content) 

    for tool_call in tool_calls:
        function_name = tool_call.function.name

        print(f"-> 모델이 함수 [{function_name}] 호출을 요청함.")

        tool_to_call = available_tools[function_name]
        tool_output = tool_to_call()

        messages.append({
            "tool_call_id": tool_call.id,
            "role": "tool",
            "name": function_name,
            "content": json.dumps(tool_output, ensure_ascii=False)
        })
    
    print("\n--- 2차 요청: 함수 결과값을 모델에게 전달하여 최종 답변 생성 ---")

    final_response = client.chat.completions.create(
        model=model_id,
        messages=messages
    )

    print(final_response.choices[0].message.content)

except RateLimitError as e:
    print("OpenAI API 사용량 초과 (429): 잠시 후 다시 시도하세요.")
except Exception as e:
    print(f"오류 발생: {e}")