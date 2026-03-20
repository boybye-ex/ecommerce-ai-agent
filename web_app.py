import os
import json
import random
import streamlit as st
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, messages_to_dict, messages_from_dict
from langgraph.graph import StateGraph

# ==========================================
# 1) Define our tools 
# ==========================================
@tool
def cancel_order(order_id: str) -> str:
    """Cancel an order that hasn't shipped."""
    return f"Order {order_id} has been successfully cancelled in our system."

@tool
def check_order_status(order_id: str) -> str:
    """Check the current shipping status of an order."""
    try:
        if random.choice([True, False]):
            raise ConnectionError("Database timeout. The order system is currently down.")
        if order_id == "A12345":
            return f"Order {order_id} is currently packaging and has not shipped yet."
        return f"Order {order_id} could not be found."
    except Exception as e:
        return f"Error executing tool: {str(e)}"

tools = [cancel_order, check_order_status]
tool_mapping = {t.name: t for t in tools}

# ==========================================
# 2) Memory Helper Functions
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
# 3) The agent "brain" & Graph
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

graph = construct_graph()

# ==========================================
# 4) The Streamlit Web UI
# ==========================================
# Configure the webpage tab title and icon
st.set_page_config(page_title="Support Agent", page_icon="🛍️")
st.title("🛍️ AI Ecommerce Support")
st.write("Welcome! I can help you check your order status or cancel your order. (Testing Order: A12345)")

# Initialize memory in Streamlit's session state
if "messages" not in st.session_state:
    st.session_state.messages = load_memory(MEMORY_FILE)

# Draw all past messages on the screen
for msg in st.session_state.messages:
    if msg.type == "human":
        with st.chat_message("user"):
            st.write(msg.content)
    elif msg.type == "ai" and msg.content:
        with st.chat_message("assistant"):
            st.write(msg.content)

# The chat input box at the bottom of the screen
if prompt := st.chat_input("How can I help you today?"):
    
    # 1. Immediately show the user's message on screen
    with st.chat_message("user"):
        st.write(prompt)
        
    # 2. Add it to our running history
    st.session_state.messages.append(HumanMessage(content=prompt))
    
    # 3. Get the AI's response (with a cool loading spinner!)
    with st.chat_message("assistant"):
        with st.spinner("Agent is thinking..."):
            example_order = {"order_id": "A12345"}
            result = graph.invoke({"order": example_order, "messages": st.session_state.messages})
            new_messages = result["messages"]
            
            # 4. Display what the AI did
            for msg in new_messages:
                if msg.type == "ai" and not msg.content and getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        # Show a nice status box when a tool is used
                        st.info(f"⚙️ Using tool: {tc['name']}...")
                elif msg.type == "ai" and msg.content:
                    # Show the final text response
                    st.write(msg.content)
                    
    # 5. Save the new messages back to session state and to the JSON file
    st.session_state.messages.extend(new_messages)
    save_memory(st.session_state.messages, MEMORY_FILE)