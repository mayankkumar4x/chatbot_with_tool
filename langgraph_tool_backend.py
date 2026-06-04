"""LangGraph backend tools and state graph configuration.

This module defines a LangChain/OpenAI chatbot backend with tool support,
SQLite checkpointing, and thread-aware state retrieval.
"""

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
# from langchain_community.tools import DuckDuckGoSearchRun
from langchain_tavily import TavilySearch
import sqlite3
import requests

# Load environment variables for API keys and configuration.
load_dotenv()

llm = ChatOpenAI(model='gpt-4o-mini')

# Instantiate the external search tool for use in the LangChain tool chain.
search = TavilySearch(max_results=2)
# print(search.invoke("AI news"))

# Optional alternative search tool, currently commented out.
# search_tool = DuckDuckGoSearchRun(region="us-en")

@tool
def calculator(first_number: float, second_number: float, operation: str) -> str:
    """A simple calculator tool that can perform basic arithmetic operations."""
    if operation == 'add':
        return str(first_number + second_number)
    elif operation == 'subtract':
        return str(first_number - second_number)
    elif operation == 'multiply':
        return str(first_number * second_number)
    elif operation == 'divide':
        if second_number == 0:
            return "Error: Division by zero is undefined."
        return str(first_number / second_number)
    else:
        return "Error: Unsupported operation. Please use add, subtract, multiply, or divide."


@tool
def get_stock_price(symbol: str) -> dict:
    """Fetches the current stock price for a given symbol using a public API."""
    api_url = f"https://finnhub.io/api/v1/quote?symbol={symbol}&token=YOUR_API_KEY"
    r = requests.get(api_url)
    if r.status_code == 200:
        return r.json()
    else:
        return {"error": f"Failed to fetch stock price for {symbol}. Status code: {r.status_code}"}

# Register the available tools and bind them to the base language model.
tools = [calculator, get_stock_price, search]
llm_with_tools = llm.bind_tools(tools)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    """Main chat node that invokes the LLM with tool support on the current state."""
    messages = state['messages']

    if not messages:
        raise ValueError("Empty messages!")
    response = llm_with_tools.invoke(messages)
    return {'messages': [response]}

# Use a SQLite database to persist checkpointed thread state across runs.
conn = sqlite3.connect(database='chatbot.db', check_same_thread=False)

tool_node = ToolNode(tools)

checkpointer = SqliteSaver(conn=conn)

# Build the state graph with a chat node and a tools node.
graph = StateGraph(ChatState)
graph.add_node('chat_node', chat_node)
graph.add_node('tools', tool_node)

graph.add_edge(START, 'chat_node')
# If chat_node triggers tool usage, route through the tools node and back.
graph.add_conditional_edges('chat_node', tools_condition)
graph.add_edge('tools', 'chat_node')

# Compile the graph into a chatbot object with checkpoint persistence.
chatbot = graph.compile(checkpointer=checkpointer)

def retrieve_all_threads():
    """Retrieve all unique thread ids from saved checkpoint metadata."""
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])
    return list(all_threads)
