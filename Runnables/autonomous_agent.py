# Load all the libraries and frameworks
from dotenv import load_dotenv
load_dotenv()

import os
import requests

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from rich import print
# Weather Tool

@tool
def get_weather(city : str)->str:
    """Get Current Weather of a City"""

    api_key = os.getenv("OPEN_WEATHER_API_KEY")
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city},IN&appid={api_key}&units=metric"

    response = requests.get(url)
    data = response.json()

    print("Debug :",data)
    
    # Error Message
    if response.status_code != 200:
        return f"Error{data.get('message',"Could not fetch Weather")}"

    temp = data["main"]["temp"]
    desc = data["weather"][0]["description"]

    return f"Weather in {city} : {desc}, {temp}°C"


# print(get_weather.invoke("Visakhapatnam"))

# Seach Tool

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def get_news(city:str)->str:

    """Describe Today's News about the City in brief and do not add any links"""

    response = tavily_client.search(
    query=f"Latest news in {city}",
    search_depth="basic",
    max_results=5
    )

    results = response.get("results", [])
    
    if not results:
        return f"No news found for {city}"
    
    news_list = []
    
    for r in results:
        title = r.get("title", "No title")
        url = r.get("url", "")
        snippet = r.get("content", "")
        
        news_list.append(
            f"- {title}\n  🔗 {url}\n  📝 {snippet[:100]}..."
        )
    
    return f"Latest news in {city}:\n\n" + "\n\n".join(news_list)

# print(get_news.invoke("Ahemdabad"))


# LLM Setup

llm = ChatGroq(model= "openai/gpt-oss-120b")

@wrap_tool_call
def human_approval(request, handler):
    """Ask for human approval before every tool call."""
    tool_name = request.tool_call["name"]
    confirm = input(f"Agent wants to call '{tool_name}'. Approve? (yes/no): ")

    if confirm.lower() != "yes":
        return ToolMessage(
            content="Tool call denied by user.",
            tool_call_id=request.tool_call["id"]
        )

    return handler(request)  


agent = create_agent(
    llm,
    tools = [get_weather, get_news],
    system_prompt= "You are a helpful city assisstant.",
    middleware = [human_approval]
)

print("City agent | type to exit to quit")

while True:
    user_input = input("You : ")
    if user_input.lower()=="exit":
        break
    result = agent.invoke({
        "messages" : [{"role": "user", "content" : user_input}]
    })
    # print("Bot: ",result['messages'][-1].content)
    print(result)