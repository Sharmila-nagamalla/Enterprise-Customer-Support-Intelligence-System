
import json
import sys
from pathlib import Path

import streamlit as st

# Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.pipeline import CustomerSupportRAG


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Support Intelligence",
    page_icon="🎧",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown(
    """
    <style>
    .main-title {
        font-size: 34px;
        font-weight: bold;
        color: #2563EB;
    }

    .sub-title {
        font-size: 16px;
        color: gray;
    }

    .response-box {
        padding: 18px;
        border-radius: 10px;
        background-color: rgba(128,128,128,0.10);
    }
    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# LOAD RAG PIPELINE
# --------------------------------------------------

@st.cache_resource
def load_pipeline():
    return CustomerSupportRAG()


try:
    pipeline = load_pipeline()

except Exception as error:

    st.error(
        f"Could not initialize the RAG pipeline: {error}"
    )

    st.info(
        "Check your .env configuration, installed dependencies, "
        "and knowledge-base files."
    )

    st.stop()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🎧 Enterprise Customer Support Intelligence System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">AI-powered customer support using RAG, hybrid retrieval, and LoRA fine-tuning.</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("⚙️ Settings")

prompt_type = st.sidebar.radio(
    "Prompt Engineering Mode",
    ["Zero-shot", "Few-shot"]
)

st.sidebar.markdown("---")

st.sidebar.subheader("System Architecture")

st.sidebar.write("1. Customer Query")
st.sidebar.write("2. Query Processing")
st.sidebar.write("3. Hybrid Retrieval")
st.sidebar.write("4. Knowledge Base")
st.sidebar.write("5. LLM Response Generation")
st.sidebar.write("6. Customer Support Output")

st.sidebar.markdown("---")

st.sidebar.caption(
    "Portfolio prototype. It does not connect to real payment, "
    "order-management, or customer-account systems."
)


# --------------------------------------------------
# CUSTOMER QUERY INPUT
# --------------------------------------------------

st.subheader("💬 Ask Customer Support")

question = st.text_area(
    "Enter your customer support question:",
    placeholder="Example: My payment was deducted but my order is not confirmed.",
    height=120
)

submit_button = st.button(
    "Generate Support Response",
    type="primary",
    use_container_width=True
)


# --------------------------------------------------
# PROCESS QUERY
# --------------------------------------------------

if submit_button:

    if not question.strip():
        st.warning("Please enter a question.")
        st.stop()

    with st.spinner(
        "Analyzing query and retrieving relevant policies..."
    ):

        try:

            result = pipeline.ask(
                question=question.strip(),
                few_shot=(prompt_type == "Few-shot")
            )

        except Exception as error:

            st.error(
                f"Error processing the query: {error}"
            )

            st.stop()


    # --------------------------------------------------
    # RESPONSE VALIDATION
    # --------------------------------------------------

    if not isinstance(result, dict):

        st.error(
            "The pipeline returned an unexpected response."
        )

        st.stop()

    st.success(
        "Customer support analysis completed!"
    )


    # --------------------------------------------------
    # MAIN RESPONSE
    # --------------------------------------------------

    st.subheader("🤖 AI Generated Response")

    response = result.get(
        "response",
        "No response generated."
    )

    st.markdown(
        f'<div class="response-box">{response}</div>',
        unsafe_allow_html=True
    )


    # --------------------------------------------------
    # INTENT AND PRIORITY
    # --------------------------------------------------

    st.subheader("📊 Query Analysis")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Detected Intent",
            str(result.get("intent", "Unknown"))
        )

    with col2:

        st.metric(
            "Priority",
            str(result.get("priority", "Unknown"))
        )

    with col3:

        escalation = result.get(
            "escalation_required",
            False
        )

        st.metric(
            "Escalation Required",
            "Yes" if escalation else "No"
        )


    # --------------------------------------------------
    # ESCALATION REASON
    # --------------------------------------------------

    escalation_reason = result.get(
        "escalation_reason",
        ""
    )

    if escalation:

        st.warning(
            f"Escalation reason: "
            f"{escalation_reason or 'Not provided'}"
        )

    else:

        st.info(
            "No escalation was indicated by the model."
        )


    # --------------------------------------------------
    # RETRIEVED KNOWLEDGE BASE SOURCES
    # --------------------------------------------------

    st.subheader(
        "📚 Retrieved Knowledge Base Sources"
    )

    sources = result.get(
        "retrieved_context",
        []
    )

    if sources:

        for index, source in enumerate(
            sources,
            start=1
        ):

            source_name = source.get(
                "source",
                "Unknown source"
            )

            source_text = source.get(
                "text",
                ""
            )

            chunk_index = source.get(
                "chunk_index",
                "N/A"
            )

            with st.expander(
                f"Source {index}: {source_name}"
            ):

                st.write(source_text)

                st.caption(
                    f"Chunk index: {chunk_index}"
                )

    else:

        st.info(
            "No knowledge-base sources were returned."
        )


    # --------------------------------------------------
    # RAW RESULT
    # --------------------------------------------------

    with st.expander(
        "View complete model output"
    ):

        st.json(result)


    # --------------------------------------------------
    # DOWNLOAD RESULT
    # --------------------------------------------------

    result_json = json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    )

    st.download_button(
        label="Download Support Analysis",
        data=result_json,
        file_name="customer_support_analysis.json",
        mime="application/json"
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Enterprise Customer Support Intelligence System | "
    "RAG + Hybrid Search + Prompt Engineering + LoRA"
)
