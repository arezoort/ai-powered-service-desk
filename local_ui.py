import gradio as gr
from local_demo import run_demo

def build_demo(generator=None):
    ask = run_demo(generator)
    def support_assistant(question):
        if not question.strip():
            return "Please enter a request.", ""
        result = ask(question[:2000])
        return result["answer"], ", ".join(result["retrieved_sources"])
    return gr.Interface(
        fn=support_assistant,
        inputs=gr.Textbox(label="Your Request", placeholder="Describe your problem..."),
        outputs=[gr.Textbox(label="AI Response"), gr.Textbox(label="Retrieved Sources")],
        title="AI-Powered Service Desk",
        description="Demo using LLM, RAG and ChromaDB. Do not enter personal data."
    )

if __name__ == "__main__":
    build_demo().launch()
