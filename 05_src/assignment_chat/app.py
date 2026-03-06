import gradio as gr

from assignment_chat.main import assignment_chat
from utils.logger import get_logger


_logs = get_logger(__name__)


def run_chat(message: str, history: list[dict]) -> str:
    return assignment_chat(message, history)


chat = gr.ChatInterface(
    fn=run_chat,
    type="messages",
    title="LabMate Norte - Assignment 2 Chat",
    description=(
        "Services: API weather brief, semantic course-lab QA, study-path generator, web search, and MCP connection.\n"
        "Guardrails block restricted topics and system prompt attacks."
    ),
)

if __name__ == "__main__":
    _logs.info("Starting assignment chat app...")
    chat.launch()
