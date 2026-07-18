import os
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage


os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_API_KEY"] = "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" 
os.environ["LANGSMITH_ENDPOINT"] = "https://eu.api.smith.langchain.com"
os.environ["LANGSMITH_PROJECT"] = "Account-Checker-Agent"

os.environ["GOOGLE_API_KEY"] = "AQ.Ab8RN6Jz9Cf9lLKA4wE2ycxzPhZ1lPm2X0uiw9QrKok7PKKzLg"

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0)

class AccountState(TypedDict):
    username: str
    balance: float
    status: str
    ai_analysis: str
    action_required: bool

ACCOUNT_DB = {
    "charlie": {"balance": 999000.0, "status": "active"}
}

def read_account_node(state: AccountState) -> AccountState:
    username = state["username"]
    if username in ACCOUNT_DB:
        return {**state, "balance": ACCOUNT_DB[username]["balance"], "status": ACCOUNT_DB[username]["status"]}
    return {**state, "status": "not_found"}

def ai_analyzer_node(state: AccountState) -> AccountState:
    print(f"\n--- AI Agent Analyzing Account for '{state['username']}' ---")
    
    system_instruction = (
        "You are a Compliance Officer. Analyze the data. "
        "If balance is over $500,000, end your reply with [FLAG]. Otherwise [APPROVE]."
    )
    user_data = f"Username: {state['username']}, Balance: ${state['balance']}, Status: {state['status']}"
    
    response = llm.invoke([
        SystemMessage(content=system_instruction),
        HumanMessage(content=user_data)
    ])
    
    # Extract clean text from Gemini's structural payload
    if isinstance(response.content, list) and len(response.content) > 0:
        ai_verdict = response.content[0].get('text', '')
    else:
        ai_verdict = str(response.content)

    print(f"AI Response:\n{ai_verdict.strip()}")
    
    action = True if "[FLAG]" in ai_verdict else False
    return {**state, "ai_analysis": ai_verdict, "action_required": action}

builder = StateGraph(AccountState)
builder.add_node("read_account", read_account_node)
builder.add_node("ai_analyzer", ai_analyzer_node)

builder.add_edge(START, "ai_analyzer")
builder.add_edge("read_account", "ai_analyzer")
builder.add_edge("ai_analyzer", END)

app = builder.compile()

if __name__ == "__main__":
    print("=== LangGraph Compliance Agent (Interactive Mode) ===")
    
    # 1. Ask the user for inputs dynamically via terminal
    input_username = input("Enter Username: ")
    
    try:
        input_balance = float(input("Enter Account Balance ($): "))
    except ValueError:
        print("Invalid number entered. Defaulting balance to $0.0")
        input_balance = 0.0
        
    input_status = input("Enter Account Status (e.g., active, suspended): ")

    # 2. Feed the entered data directly into the initial state
    initial_state = {
        "username": input_username, 
        "balance": input_balance, 
        "status": input_status, 
        "ai_analysis": "", 
        "action_required": False
    }
    
    # 3. Launch the agent workflow
    app.invoke(initial_state)