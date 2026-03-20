import streamlit as st
from langchain_core.messages import HumanMessage

# IMPORT THE BRAIN AND MEMORY FROM YOUR new agent.py FILE
from agent import graph, load_memory, save_memory, MEMORY_FILE

# ==========================================
# The Streamlit Web UI
# ==========================================
st.set_page_config(page_title="Support Agent", page_icon="🛍️")
st.title("🛍️ AI Ecommerce Support")
st.write("Welcome! I can help you check your order status or cancel your order. (Testing Order: A12345)")

if "messages" not in st.session_state:
    st.session_state.messages = load_memory(MEMORY_FILE)

for msg in st.session_state.messages:
    if msg.type == "human":
        with st.chat_message("user"):
            st.write(msg.content)
    elif msg.type == "ai" and msg.content:
        with st.chat_message("assistant"):
            st.write(msg.content)

if prompt := st.chat_input("How can I help you today?"):
    with st.chat_message("user"):
        st.write(prompt)
        
    st.session_state.messages.append(HumanMessage(content=prompt))
    
    with st.chat_message("assistant"):
        with st.spinner("Agent is thinking..."):
            example_order = {"order_id": "A12345"}
            
            # Use the graph we imported from agent.py
            result = graph.invoke({"order": example_order, "messages": st.session_state.messages})
            new_messages = result["messages"]
            
            for msg in new_messages:
                if msg.type == "ai" and not msg.content and getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        st.info(f"⚙️ Using tool: {tc['name']}...")
                elif msg.type == "ai" and msg.content:
                    st.write(msg.content)
                    
    st.session_state.messages.extend(new_messages)
    save_memory(st.session_state.messages, MEMORY_FILE)
