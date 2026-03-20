# 🛍️ Ecommerce AI Support Agent

An intelligent, stateful customer support agent built with Python, LangGraph, and Streamlit.

This application demonstrates a modern AI agent architecture that can dynamically route user requests, execute simulated backend tools, handle execution errors gracefully, and maintain conversational memory across sessions.

## 🌟 Features

* **Tool Calling:** Dynamically uses tools like `check_order_status` and `cancel_order`.
* **Stateful Memory:** Persists conversation history locally using JSON, allowing the agent to remember context across restarts.
* **Error Handling:** Gracefully recovers from simulated API timeouts without crashing.
* **Interactive UI:** Built with Streamlit for a clean, user-friendly chat experience.

## 🚀 Getting Started

### Prerequisites

* Python 3.9+
* A Google Gemini API Key

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/YourUsername/your-repo-name.git
   cd your-repo-name
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Create a `.env` file in the root directory and add your API key:
   ```
   GOOGLE_API_KEY=your_gemini_api_key_here
   ```

### Run the App

```bash
streamlit run app.py
```

## 📁 Project Structure

* `app.py` - Streamlit web interface (main entry point)
* `agent.py` - LangGraph logic and memory helpers
* `tools.py` - Tool definitions (`cancel_order`, `check_order_status`)
* `support_agent.py` - CLI version with interactive terminal chat
* `web_app.py` - Legacy single-file version (backup)
* `agent_memory.json` - Local conversation history (auto-created)
