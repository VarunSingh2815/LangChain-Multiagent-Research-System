
import streamlit as st
import time
from datetime import datetime

from src.agents.agents import (
    build_Search_agent,
    build_Scrape_agent,
    writer_chain,
    critic_chain,
)

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

.stApp {
    background:
        radial-gradient(circle at top left, rgba(0,191,255,.13), transparent 32%),
        radial-gradient(circle at bottom right, rgba(124,58,237,.12), transparent 30%),
        linear-gradient(180deg, #07111f, #0a1729);
    color: #edf3ff;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

#MainMenu, footer, header {
    visibility: hidden;
}

.block-container {
    max-width: 1200px;
    padding: 2rem 2rem 4rem;
}

.hero {
    text-align: center;
    padding: 3rem 0 2rem;
}

.eyebrow {
    font-family: 'DM Mono', monospace;
    color: #38bdf8;
    letter-spacing: .22em;
    font-size: .75rem;
    margin-bottom: 1rem;
}

.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2.7rem, 6vw, 4.8rem);
    font-weight: 800;
    color: #f8fbff;
    line-height: 1.1;
    margin: 0;
}

.hero h1 span {
    background: linear-gradient(135deg, #38bdf8, #8b5cf6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    color: #b5c3d9;
    font-size: 1rem;
    max-width: 650px;
    margin: 1rem auto;
    line-height: 1.7;
}

.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
    color: #f8fbff;
    margin-bottom: 1rem;
}

.input-card {
    background: rgba(255,255,255,.045);
    border: 1px solid rgba(56,189,248,.2);
    border-radius: 20px;
    padding: 1.5rem;
}

.stTextInput label {
    color: #38bdf8 !important;
    font-family: 'DM Mono', monospace !important;
}

.stTextInput input {
    background: rgba(255,255,255,.06) !important;
    color: white !important;
    border: 1px solid rgba(56,189,248,.3) !important;
    border-radius: 12px !important;
}

.stTextInput input:focus {
    border-color: #38bdf8 !important;
    box-shadow: 0 0 0 2px rgba(56,189,248,.15) !important;
}

.stButton button {
    background: linear-gradient(135deg, #38bdf8, #8b5cf6);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: 700;
    min-height: 45px;
    transition: .2s ease;
}

.stButton button:hover {
    transform: translateY(-2px);
    border: none;
    color: white;
    box-shadow: 0 8px 25px rgba(56,189,248,.25);
}

div[data-testid="stExpander"] {
    background: rgba(255,255,255,.025);
    border: 1px solid rgba(255,255,255,.09);
    border-radius: 14px;
}

.report-box {
    background: rgba(255,255,255,.035);
    border: 1px solid rgba(56,189,248,.22);
    border-radius: 18px;
    padding: 1.5rem;
    margin-top: 1rem;
}

.footer {
    text-align: center;
    color: #71839d;
    font-family: 'DM Mono', monospace;
    font-size: .7rem;
    margin-top: 3rem;
    letter-spacing: .08em;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def extract_text(output):
    """
    Converts LangChain/LangGraph outputs into readable text.
    Supports strings, AIMessage objects and common dictionaries.
    """

    if output is None:
        return ""

    if isinstance(output, str):
        return output

    if hasattr(output, "content"):
        content = output.content

        if isinstance(content, str):
            return content

        return str(content)

    if isinstance(output, dict):

        for key in ("output", "text", "report", "content"):
            if key in output:
                return extract_text(output[key])

        if "messages" in output:
            messages = output["messages"]

            if messages:
                return extract_text(messages[-1])

    return str(output)


def get_agent_response(agent_output):
    """Extract the last message returned by a LangGraph agent."""

    if isinstance(agent_output, dict):
        messages = agent_output.get("messages")

        if messages:
            return extract_text(messages[-1])

    return extract_text(agent_output)



def run_agent_step(title, description, function):

    status = st.status(
        f"⏳ {title}",
        expanded=True,
        state="running",
    )

    try:
        with status:
            st.write(description)

            start_time = time.time()
            output = function()
            elapsed = time.time() - start_time

            st.write(f"Completed in {elapsed:.2f} seconds.")

        status.update(
            label=f"✓ {title} completed",
            state="complete",
            expanded=False,
        )

        return output

    except Exception as error:

        status.update(
            label=f"✗ {title} failed",
            state="error",
            expanded=True,
        )

        raise



# ============================================================
# 4. SESSION STATE
# ============================================================

if "results" not in st.session_state:
    st.session_state.results = {}

if "last_topic" not in st.session_state:
    st.session_state.last_topic = ""

if "error" not in st.session_state:
    st.session_state.error = None


# ============================================================
# 5. HERO SECTION
# ============================================================

st.markdown("""
<div class="hero">
    <div class="eyebrow">MULTI-AGENT AI SYSTEM</div>

    <h1>Researcher<span>Agent</span></h1>

    <div class="subtitle">
        Four specialized AI agents collaborate to research,
        extract information, write detailed reports and
        critically evaluate the final output.
    </div>
</div>
""", unsafe_allow_html=True)

st.divider()


# ============================================================
# 6. INPUT SECTION
# ============================================================

col_input, col_pipeline = st.columns([1.1, 0.9], gap="large")

with col_input:

    st.markdown(
        '<div class="section-title">Research Workspace</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):

        with st.form("research_form"):

            topic = st.text_input(
                "RESEARCH TOPIC",
                placeholder="e.g. Future of AI agents in the IT industry",
            )

            submitted = st.form_submit_button(
                "⚡ Run Research Pipeline",
                use_container_width=True,
            )

    st.caption("Example research topics")

    examples = [
        "Future of LLMs in the technology industry",
        "Latest AI agents and frameworks in 2026",
        "Roadmap for AGI development",
    ]

    for example in examples:
        st.markdown(f"- {example}")


# ============================================================
# 7. PIPELINE EXECUTION
# ============================================================

with col_pipeline:

    st.markdown(
        '<div class="section-title">Agent Pipeline</div>',
        unsafe_allow_html=True,
    )

    st.markdown("""
    Each stage runs sequentially. The next agent receives
    the output of the previous stages.
    """)

    st.markdown("""
    1. 🔍 Search Agent
    2. 📄 Reader Agent
    3. ✍️ Writer Chain
    4. 🧐 Critic Chain
    """)


if submitted:

    if not topic.strip():

        st.warning("Please enter a research topic first.")

    else:

        # Reset previous results
        st.session_state.results = {}
        st.session_state.error = None
        st.session_state.last_topic = topic.strip()

        results = {}

        try:

            st.divider()

            st.markdown(
                '<div class="section-title">Live Execution</div>',
                unsafe_allow_html=True,
            )

            # ------------------------------------------------
            # STEP 1: SEARCH AGENT
            # ------------------------------------------------

            def execute_search():

                search_agent = build_Search_agent()

                response = search_agent.invoke({
                    "messages": [
                        (
                            "user",
                            f"Find recent, reliable and detailed "
                            f"information about: {topic.strip()}"
                        )
                    ]
                })

                return get_agent_response(response)

            results["search"] = run_agent_step(
                "Search Agent",
                "Searching for recent and reliable information.",
                execute_search,
            )

            st.session_state.results = dict(results)

            # ------------------------------------------------
            # STEP 2: READER AGENT
            # ------------------------------------------------

            def execute_reader():

                reader_agent = build_Scrape_agent()

                response = reader_agent.invoke({
                    "messages": [
                        (
                            "user",
                            f"Based on the following search results "
                            f"about '{topic.strip()}', select the "
                            f"most relevant URL and scrape it for "
                            f"detailed information.\n\n"
                            f"Search Results:\n{results['search'][:2000]}"
                        )
                    ]
                })

                return get_agent_response(response)

            results["reader"] = run_agent_step(
                "Reader Agent",
                "Extracting detailed content from relevant sources.",
                execute_reader,
            )

            st.session_state.results = dict(results)

            # ------------------------------------------------
            # STEP 3: WRITER CHAIN
            # ------------------------------------------------

            def execute_writer():

                research_combined = (
                    f"RESEARCH TOPIC:\n{topic.strip()}\n\n"
                    f"SEARCH RESULTS:\n{results['search']}\n\n"
                    f"SCRAPED CONTENT:\n{results['reader']}"
                )

                response = writer_chain.invoke({
                    "topic": topic.strip(),
                    "research": research_combined,
                })

                return extract_text(response)

            results["writer"] = run_agent_step(
                "Writer Chain",
                "Preparing the comprehensive research report.",
                execute_writer,
            )

            st.session_state.results = dict(results)

            # ------------------------------------------------
            # STEP 4: CRITIC CHAIN
            # ------------------------------------------------

            def execute_critic():

                response = critic_chain.invoke({
                    "report": results["writer"]
                })

                return extract_text(response)

            results["critic"] = run_agent_step(
                "Critic Chain",
                "Reviewing accuracy, clarity and completeness.",
                execute_critic,
            )

            st.session_state.results = dict(results)

            st.success("Research pipeline completed successfully!")

        except Exception as error:

            st.session_state.error = str(error)

            st.error(
                f"Pipeline failed: {error}"
            )

            st.info(
                "The outputs from previously completed agents "
                "have been preserved."
            )


# ============================================================
# 8. RESULTS SECTION
# ============================================================

results = st.session_state.results

if results:

    st.divider()

    st.markdown(
        '<div class="section-title">Research Results</div>',
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # RAW SEARCH RESULTS
    # --------------------------------------------------------

    if "search" in results:

        with st.expander("🔍 Search Agent Output"):

            st.text(results["search"])

    # --------------------------------------------------------
    # RAW READER OUTPUT
    # --------------------------------------------------------

    if "reader" in results:

        with st.expander("📄 Reader Agent Output"):

            st.text(results["reader"])

    # --------------------------------------------------------
    # FINAL RESEARCH REPORT
    # --------------------------------------------------------

    if "writer" in results:

        st.markdown("### 📝 Final Research Report")

        st.markdown(
            results["writer"]
        )

        report_name = (
            "research_report_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
            + ".md"
        )

        st.download_button(
            label="⬇️ Download Research Report",
            data=results["writer"],
            file_name=report_name,
            mime="text/markdown",
            use_container_width=True,
        )

    # --------------------------------------------------------
    # CRITIC FEEDBACK
    # --------------------------------------------------------

    if "critic" in results:

        st.markdown("### 🧐 Critic Feedback")

        st.markdown(
            results["critic"]
        )

    # --------------------------------------------------------
    # PIPELINE SUMMARY
    # --------------------------------------------------------

    st.divider()

    completed = len(results)

    st.metric(
        "Completed Pipeline Stages",
        f"{completed}/4",
    )


# ============================================================
# 9. ERROR DISPLAY
# ============================================================

if st.session_state.error and not results:

    st.error(st.session_state.error)


# ============================================================
# 10. FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    RESEARCH AGENT · LANGCHAIN · MULTI-AGENT AI · STREAMLIT
</div>
""", unsafe_allow_html=True)
