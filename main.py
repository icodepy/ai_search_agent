
from dotenv import load_dotenv

load_dotenv()

from langchain_ollama import  ChatOllama
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage

@tool
def search(query:str)->str:
    """
    Tool that searches over the internet
    :param query: the query to search for
    :return: the search result
    """
    print(f"searching for " + query)
    return "Tokyo weather is sunny"


llm = ChatOllama(temperature=0, model="llama3.2:1b")
tools = [search]
agent = create_agent(model=llm, tools=tools)


def main():
    print("Hello from ai-search-agent!")
    result = agent.invoke({"messages":HumanMessage(content="What is the weather in Tokyo")})
    print(result)



if __name__ == "__main__":
    main()
