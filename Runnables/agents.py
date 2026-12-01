# Load all the libraries and frameworks
from dotenv import load_dotenv
load_dotenv()

import os
import requests

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient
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

llm = ChatGroq(model= "openai/gpt-oss-20b")

tools = {
    "get_weather": get_weather,
    "get_news": get_news
}

llm_with_tool = llm.bind_tools([get_weather,get_news])

# Agent Loop 

messages = []

print("City intelligence System")
print("type Exit to quit")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    messages.append(HumanMessage(content = user_input))

    # to get results of the tools
    while True:
        result = llm_with_tool.invoke(messages)

        messages.append(result)

        # if tool is required 
        if result.tool_calls:
            denied = False

            for tool_call in result.tool_calls:
                tool_name = tool_call["name"]

                # HUMAN_IN_THE_LOOP
                confirm = input(f"Agent wants to call {tool_name} Approve (yes/no)")

                if confirm.lower() != "yes":
                    print(f"Tool Call {tool_name} denied and Cannot get the latest information")
                    tool_result = "The user denied this tool call."
                    denied = True
                   
                else:
                    # Execute Tool
                    tool_result = tools[tool_name].invoke(tool_call)

                messages.append(
                    ToolMessage(
                        content = tool_result,
                        tool_call_id = tool_call['id']
                    )
                )

            if denied:
                messages.append(
                    HumanMessage(
                        content="One or more tool calls were denied. "
                        "Do not retry them. Respond using only "
                        "the information already available."
                    )
            )


            continue

        else:
            print(result.content)
            break
                


# User Input
#     ↓
# LLM (decides tool)
#     ↓
# Tool Executes
#     ↓
# ToolMessage added
#     ↓
# Loop again
#     ↓
# LLM (final answer)