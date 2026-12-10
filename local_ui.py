import gradio as gr
from local_demo import run_demo
from local_triage import classify_ticket

def build_demo(generator=None):
    ask = run_demo(generator)
    def support_assistant(question):
        if not question.strip():
            return "Please enter a request.", "", {}
        question = question[:2000]
        result = ask(question)
        return result["answer"], ", ".join(result["retrieved_sources"]), classify_ticket(question)
    return gr.Interface(
        fn=support_assistant,
        inputs=gr.Textbox(label="Your Request", placeholder="Describe your problem..."),
        outputs=[gr.Textbox(label="AI Response"), gr.Textbox(label="Retrieved Sources"),
                 gr.JSON(label="Rule-based Ticket Triage")],
        title="AI-Powered Service Desk",
        description="Local LLM, RAG, ChromaDB and rule-based triage. Synthetic demo only; do not enter personal data."
    )

if __name__ == "__main__":
    build_demo().launch()
