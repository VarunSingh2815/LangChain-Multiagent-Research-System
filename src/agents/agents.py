
import os
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from src.tools.tools import web_search, scrape_url


# ==========================================
# 1. ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is missing. Check your .env file."
    )


# ==========================================
# 2. GEMINI MODEL CONFIGURATION
# =========================================
MODEL_NAME = "gemini-3.5-flash-lite"


def get_llm(max_tokens=1200):

    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        temperature=0,
        google_api_key=GEMINI_API_KEY,
        max_output_tokens=max_tokens,
        max_retries=2,
        timeout=60,
    )


# Shared LLM for Writer and Critic
llm = get_llm(max_tokens=1200)


# ==========================================
# 3. TEXT LIMIT HELPER
# ==========================================

def limit_text(text, max_chars):

    if text is None:
        return ""

    if not isinstance(text, str):
        text = str(text)

    if len(text) > max_chars:
        return text[:max_chars] + "\n\n[Content truncated]"

    return text


# ==========================================
# 4. SEARCH AGENT
# ==========================================

def build_Search_agent():

    search_llm = get_llm(max_tokens=700)

    return create_agent(
        model=search_llm,
        tools=[web_search],
        system_prompt="""
        You are a professional research search agent.

        Your task:

        1. Search for reliable and relevant information.
        2. Find a maximum of 5 useful sources.
        3. Include source titles and URLs.
        4. Provide short summaries.
        5. Avoid duplicate sources.
        6. Prefer recent and trustworthy information.
        7. Keep your final response concise.

        Do not write a detailed research report.
        """
    )


# ==========================================
# 5. SCRAPE / READER AGENT
# ==========================================

def build_Scrape_agent():

    scrape_llm = get_llm(max_tokens=1000)

    return create_agent(
        model=scrape_llm,
        tools=[scrape_url],
        system_prompt="""
        You are a professional research webpage reader.

        Your task:

        1. Identify the most relevant URL from the search results.
        2. Scrape the selected webpage using the scrape_url tool.
        3. Extract information relevant to the research topic.
        4. Focus on important facts, statistics and findings.
        5. Avoid advertisements and unrelated content.
        6. Do not repeat information.
        7. Return a concise summary of maximum 400 words.
        8. Preserve source URLs where available.

        Do not write the final research report.
        """
    )


# ==========================================
# 6. WRITER CHAIN
# ==========================================

writer_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are an expert research writer.

        Write accurate, structured and professional research reports.

        Rules:
        1. Use only the supplied research information.
        2. Do not invent facts or statistics.
        3. Clearly distinguish verified facts from uncertain claims.
        4. Include relevant source URLs.
        5. Avoid unnecessary repetition.
        """
    ),

    (
        "human",
        """
        Write a research report on the following topic.

        Topic:
        {topic}

        Research Gathered:
        {research}

        Use this structure:

        1. Introduction

        2. Key Findings
           - Finding 1
           - Finding 2
           - Finding 3

        3. Detailed Analysis

        4. Conclusion

        5. Sources

        Include relevant URLs from the research.

        Keep the report informative and professional.
        """
    )

])

writer_chain = (
    writer_prompt
    | llm
    | StrOutputParser()
)


# ==========================================
# 7. CRITIC CHAIN
# ==========================================

critic_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are a professional research critic.

        Evaluate reports based on:

        - Accuracy
        - Clarity
        - Research quality
        - Structure
        - Completeness
        - Source reliability

        Be honest and constructive.

        Do not invent errors or facts.
        """
    ),

    (
        "human",
        """
        Review the research report below.

        Report:
        {report}

        Respond in this exact format:

        Score: X/10

        Strengths:
        - Point 1
        - Point 2

        Areas to Improve:
        - Point 1
        - Point 2

        One line verdict:
        Your verdict.
        """
    )

])

critic_chain = (
    critic_prompt
    | llm
    | StrOutputParser()
)
