import random
from langchain.tools import tool

# ==========================================
# Tool Definitions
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

# Export these so other files can import them
tools = [cancel_order, check_order_status]
tool_mapping = {t.name: t for t in tools}
