import os
import json
import random
from dotenv import load_dotenv

# Load environment variables from the .env file
load_dotenv()

from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, messages_to_dict, messages_from_dict
from langgraph.graph import StateGraph

# ==========================================
# 1) Define our tools (with error handling!)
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
    """Translates LangChain messages into text and saves them to a JSON file."""
    # Convert the complex python objects into a simple dictionary
    dict_messages = messages_to_dict(history)
    with open(filepath, "w") as file:
        json.dump(dict_messages, file, indent=4)

def load_memory(filepath):
    """Loads text from a JSON file and translates it back into LangChain messages."""
    if os.path.exists(filepath):
        with open(filepath, "r") as file:
            dict_messages = json.load(file)
            # Convert the simple dictionary back into complex python objects
            return messages_from_dict(dict_messages)
    # If the file doesn't exist yet, return an empty list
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
# 4) The Conversation Loop with Memory
# ==========================================
if __name__ == "__main__":
    example_order = {"order_id": "A12345"}
    
    # Load past memory from the file when the script starts!
    conversation_history = load_memory(MEMORY_FILE)
    
    print("\n" + "="*50)
    print("🤖 Ecommerce Support Agent is ready!")
    print(f"Loaded {len(conversation_history)} past messages from memory.")
    print("Type 'quit' or 'exit' to stop the chat.")
    print("="*50 + "\n")
    
    while True:
        user_text = input("🧑 Customer: ")
        
        if user_text.lower() in ['quit', 'exit']:
            print("👋 Ending conversation. Goodbye!")
            break
            
        conversation_history.append(HumanMessage(content=user_text))
        
        result = graph.invoke({"order": example_order, "messages": conversation_history})
        new_messages = result["messages"]
        
        for msg in new_messages:
            if msg.type == "ai" and not msg.content and getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    print(f"🤖 AI Action: [Decided to use tool -> {tc['name']}]")
            elif msg.type == "tool":
                print(f"⚙️ Tool Output: {msg.content}")
            elif msg.type == "ai" and msg.content:
                print(f"🤖 AI: {msg.content}")
        
        conversation_history.extend(new_messages)
        
        # Save the updated memory to the file after every turn!
        save_memory(conversation_history, MEMORY_FILE)
        
        print("-" * 50)