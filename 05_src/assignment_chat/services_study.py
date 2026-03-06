LAB_PATHS = {
    "prompting": [
        "01_materials/labs/01_1_introduction.ipynb",
        "01_materials/slides/04_prompt_engineering.pdf",
    ],
    "embeddings": [
        "01_materials/labs/02_3_embeddings.ipynb",
        "01_materials/labs/02_4_embeddings_api.ipynb",
    ],
    "rag": [
        "01_materials/labs/02_5_vectordb.ipynb",
        "01_materials/labs/02_6_embeddings_at_scale.ipynb",
        "01_materials/slides/05_rag.pdf",
    ],
    "evaluation": [
        "01_materials/labs/03_1_eval_logprobs.ipynb",
        "01_materials/labs/03_2_eval_retrieval.ipynb",
        "01_materials/labs/03_4_eval_ai_judge.ipynb",
    ],
    "tools": [
        "01_materials/labs/05_1_tools.ipynb",
        "01_materials/labs/05_2_langchain_agent.ipynb",
        "01_materials/slides/06_agents.pdf",
    ],
    "mcp": [
        "01_materials/labs/06_1_mcp.ipynb",
        "01_materials/slides/06_agents.pdf",
    ],
}


def build_study_path(topic: str, level: str, weekly_hours: int) -> str:
    """Function-calling service that builds a course-grounded study sequence."""
    normalized = topic.strip().lower()
    matched = None
    for key in LAB_PATHS:
        if key in normalized:
            matched = key
            break
    if matched is None:
        matched = "tools"

    hours = max(1, min(weekly_hours, 20))
    level = level.lower().strip()
    if level not in {"beginner", "intermediate", "advanced"}:
        level = "beginner"

    labs = LAB_PATHS[matched]
    if level == "beginner":
        steps = [
            "Read/skim the first resource and write 5 key ideas.",
            "Run the notebook end-to-end once.",
            "Re-run with one parameter/prompt change and compare outputs.",
            "Write a short summary of what worked and failed.",
        ]
    elif level == "intermediate":
        steps = [
            "Run all listed resources and capture metrics/results.",
            "Refactor one notebook section into reusable functions.",
            "Add a small ablation (prompt/model/chunk size/tool choice).",
            "Document tradeoffs and a recommended default.",
        ]
    else:
        steps = [
            "Create a baseline from the listed resources.",
            "Implement two alternatives and evaluate with explicit criteria.",
            "Add error handling/guardrails and run stress tests.",
            "Publish a short technical report with reproducible settings.",
        ]

    output = [
        f"Study path for topic '{matched}' ({level}, {hours} hours/week):",
        "Resources:",
    ]
    output.extend([f"- {item}" for item in labs])
    output.append("Plan:")
    output.extend([f"- {idx+1}. {step}" for idx, step in enumerate(steps)])
    output.append(f"Pacing tip: budget about {max(1, hours // len(steps))} focused hours per step.")
    return "\n".join(output)

