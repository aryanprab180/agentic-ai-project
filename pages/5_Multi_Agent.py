"""
multi_agent.py

Streamlit app that implements a Multi-Agent Collaboration workflow using LangGraph,
translated from a Jupyter notebook into a Streamlit multi-agent page.
"""

import streamlit as st
import asyncio
import functools
import os
from typing import Sequence, Any, Literal


# LangChain / LangGraph imports (same as the notebook)
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool, Tool
from langchain_experimental.utilities import PythonREPL
from ddgs import DDGS
from langchain.globals import set_debug
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode


# Optional: matplotlib/pandas for any displayed output from python_repl (if returned)
import matplotlib.pyplot as plt
import pandas as pd


# ---------------------------
# Utilities / Validation
# ---------------------------

def validate_openai_key(key: str) -> bool:
    """Simple OpenAI key validation. Adjust as needed."""
    return bool(key and (key.startswith("sk-") or len(key) > 20))

# ---------------------------
# Streamlit page setup & UI helpers
# ---------------------------

st.set_page_config(page_title="Multi-Agent Collaboration", page_icon="🤝", layout="centered")

def setup_header():
    st.title("Multi-Agent Collaboration")
    st.markdown("AI agents collaborating using LangGraph — create agents, tools, and a workflow graph.")
    st.caption("Data Science Dojo | Copyright (c) 2016-2025")

def show_info_rows():
    st.info(
        "This demo runs 2 agents (Researcher & Chart Generator) plus a Tool node. "
        "Agents can call tools and coordinate using a LangGraph workflow."
    )


# ---------------------------
# API key configuration (gating)
# ---------------------------


def configure_openai_key() -> bool:
    """
    Ensures OPENAI_API_KEY is available in session_state (or environment).
    Renders a small UI to enter it if missing.
    """
    openai_key = st.session_state.get("openai_api_key", os.environ.get("OPENAI_API_KEY", ""))
    container = st.container()
    with container:
        if not openai_key:
            st.markdown("### 🔑 Enter OpenAI API Key")
            key_input = st.text_input("OpenAI API Key", type="password", placeholder="sk-...", key="openai_key_input")
            if st.button("Set Key", use_container_width=True):
                if validate_openai_key(key_input):
                    st.session_state["openai_api_key"] = key_input
                    os.environ["OPENAI_API_KEY"] = key_input
                    st.success("✅ OpenAI API key configured.")
                    st.experimental_rerun()
                else:
                    st.error("❌ Invalid OpenAI key format. It typically starts with `sk-`.")
            return False
        else:
            st.success("✅ OpenAI API key present.")
            # ensure environment variable is set for libraries that read it from env
            os.environ["OPENAI_API_KEY"] = openai_key
            return True

# ---------------------------
# Create agent helper (from notebook)
# ---------------------------

def create_agent(llm, tools, system_message: str):
    """
    Create an agent pipeline (ChatPromptTemplate | llm.bind_tools(tools))
    Mirroring notebook: system message + MessagesPlaceholder
    """
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful AI assistant, collaborating with other assistants."
            " Use the provided tools to progress towards answering the question."
            " If you are unable to fully answer, that's OK, another assistant with different tools "
            " will help where you left off. Execute what you can to make progress."
            " If you or any of the other assistants have the final answer or deliverable,"
            " prefix your response with FINAL ANSWER so the team knows to stop."
            " You have access to the following tools: {tool_names}.\