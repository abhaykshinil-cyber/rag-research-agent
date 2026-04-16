"""
agent.py — LangChain agent construction and invocation.

The agent is a ReAct-style tool-calling agent powered by Gemini 2.5 Flash.
It selects between two tools:
  - retrieve_from_pdf  →  search the indexed PDF
  - TavilySearch       →  live web search for recent / external information
"""

from langchain.chat_models import init_chat_model
from langchain.agents import create_react_agent, AgentExecutor
from langchain.prompts import PromptTemplate

from .config import Config

SYSTEM_PROMPT = """You are a helpful research assistant with access to two tools:

1. retrieve_from_pdf: Use this to find information from the
   "Attention Is All You Need" research paper.
2. TavilySearch: Use this to find current information not in the
   paper (recent events, updates, newer techniques, etc.)

Strategy:
- For questions about the paper content → use retrieve_from_pdf first.
- For questions about recent events or topics not covered in the paper → use TavilySearch.
- Combine both tools when a question requires comparing paper concepts with recent advances.

You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""


def build_agent(cfg: Config, tools: list) -> AgentExecutor:
    """
    Construct and return a LangChain AgentExecutor.

    Args:
        cfg:   Populated Config dataclass.
        tools: List of LangChain tool callables.

    Returns:
        Runnable AgentExecutor that accepts {"input": str}.
    """
    llm = init_chat_model(cfg.llm_model, api_key=cfg.gemini_api_key)

    prompt = PromptTemplate.from_template(SYSTEM_PROMPT)
    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=10,
    )


def run_query(executor: AgentExecutor, query: str) -> str:
    """
    Invoke the agent with a user query and return the final answer.

    Args:
        executor: Constructed AgentExecutor.
        query:    Natural-language question from the user.

    Returns:
        Final answer string from the agent.
    """
    response = executor.invoke({"input": query})
    return response.get("output", "")
