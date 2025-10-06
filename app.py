import streamlit as st
from backend.rag_pipeline import initialize_rag
from backend.utils import classify_intent
from langchain.chat_models import ChatOpenAI
import os

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")
st.title("⚡ RAG Chatbot for NEC + Wattmonk")

st.sidebar.header("ℹ️ Info")
st.sidebar.write("This chatbot can answer:")
st.sidebar.markdown("- 🧩 **NEC Code** questions\n- 🏢 **Wattmonk** company questions\n- 💬 General queries")

# Initialize RAG chains (cached so it loads once)
@st.cache_resource
def load_chains():
    nec_chain, watt_chain = initialize_rag()
    return nec_chain, watt_chain

nec_chain, watt_chain = load_chains()
llm_general = ChatOpenAI(model="gpt-4-turbo", temperature=0.3, openai_api_key=os.getenv("OPENAI_API_KEY"))

query = st.text_input("💭 Ask your question:")

if st.button("Ask"):
    if not query:
        st.warning("Please enter a question.")
    else:
        with st.spinner("🔍 Retrieving relevant information..."):
            intent = classify_intent(query)
            if intent == "nec":
                result = nec_chain(query)
            elif intent == "wattmonk":
                result = watt_chain(query)
            else:
                response = llm_general.invoke(query)
                result = {"result": response.content, "source_documents": []}

        st.markdown(f"**🧭 Intent:** `{intent}`")
        st.markdown("### 💡 Answer:")
        st.write(result["result"])

        if result["source_documents"]:
            st.markdown("---")
            st.markdown("### 📚 Sources:")
            for i, doc in enumerate(result["source_documents"], 1):
                st.markdown(f"**{i}.** {doc.metadata.get('source', 'Document')}")
