
from dotenv import load_dotenv
import os

load_dotenv()
OLLAMA_BASE_MODEL = os.getenv("OLLAMA_BASE_MODEL")

from langchain_ollama import  ChatOllama
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from tavily import TavilyClient

tavily = TavilyClient()

@tool
def search(user_query:str)->str:
    """
    Tool that searches over the internet
    Just return the refined results. No garbage.
    Args:
        user_query: the query to search for
    Returns:
        the search result
    """
    print(f"searching for " + user_query)
    return tavily.search(query=user_query)


llm = ChatOllama(temperature=0, model=OLLAMA_BASE_MODEL,
    reasoning=False,
    num_ctx=2048,
    num_predict=256)
tools = [search]
agent = create_agent(model=llm, tools=tools)


def main():
    result = agent.invoke({"messages":HumanMessage(content="How is the weather in Tokyo?")})
    print(result)



if __name__ == "__main__":
    main()
