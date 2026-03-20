import os
import json
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, ToolMessage, messages_to_dict, messages_from_dict
from langgraph.graph import StateGraph

# IMPORT THE TOOLS FROM YOUR NEW tools.py FILE
from tools import tools, tool_mapping

load_dotenv()

# ==========================================
# Memory Helper Functions
# ==========================================
MEMORY_FILE = "agent_memory.json"

def save_memory(history, filepath):
    dict_messages = messages_to_dict(history)
    with open(filepath, "w") as file:
        json.dump(dict_messages, file, indent=4)

def load_memory(filepath):
    if os.path.exists(filepath):
        with open(filepath, "r") as file:
            dict_messages = json.load(file)
            return messages_from_dict(dict_messages)
    return []

# ==========================================
# The Agent "Brain" & Graph
# ==========================================
def call_model(state):
    msgs = state["messages"]
    order = state.get("order", {"order_id": "UNKNOWN"})
    
    prompt = (
        f"You are a helpful ecommerce support agent.\n"
        f"The user's current ORDER ID is: {order['order_id']}\n"
        f"Use the provided tools to assist the user with their order if needed.\n"
        f"Always reply politely."
    )
    
    full = [SystemMessage(content=prompt)] + msgs
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    llm_with_tools = llm.bind_tools(tools)
    
    first = llm_with_tools.invoke(full)
    out = [first]
    
    if getattr(first, "tool_calls", None):
        for tc in first.tool_calls:
            tool_name = tc["name"]
            tool_to_run = tool_mapping[tool_name]
            result = tool_to_run.invoke(tc["args"])
            out.append(ToolMessage(content=result, tool_call_id=tc["id"]))
        
        second = llm_with_tools.invoke(full + out)
        out.append(second)
        
    return {"messages": out}

def construct_graph():
    g = StateGraph(dict)
    g.add_node("assistant", call_model)
    g.set_entry_point("assistant")
    return g.compile()

# We compile the graph here so app.py can just import the finished product
graph = construct_graph()
