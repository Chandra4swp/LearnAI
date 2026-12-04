from __future__ import annotations

import os
from urllib.parse import quote_plus
from typing import TypedDict

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

load_dotenv()


class LearningState(TypedDict, total=False):
    learner_type: str
    experience: str
    goal: str
    topic: str
    topic_context: str
    roadmap: str
    videos: str
    plan: str
    answer: str


TOPICS = {
    "Python and data foundations": "Python, NumPy/Pandas, data cleaning, visualization, and train/test splits.",
    "Machine learning fundamentals": "Linear and logistic regression, classification metrics, numerical/categorical data, generalization, and overfitting.",
    "Neural networks and deep learning": "Perceptrons, hidden layers, activation functions, optimization, and practical model evaluation.",
    "Embeddings and large language models": "Embeddings, tokens, Transformers, prompting, context windows, and retrieval-augmented generation.",
    "Production AI systems": "Evaluation, monitoring, deployment, latency, cost, security, fairness, and responsible AI.",
    "LangChain and LangGraph application engineering": "Models, prompts, tools, structured output, graph state, deterministic workflows, and agentic workflows.",
}

ROADMAPS = {
    "Python and data foundations": [
        "1. Python essentials and virtual environments",
        "2. NumPy and Pandas for data work",
        "3. Data cleaning, visualization, and feature preparation",
        "4. Train/test splits and a first scikit-learn model",
        "5. Build a small data project connected to your goal",
    ],
    "Machine learning fundamentals": [
        "1. Python/data foundations and problem framing",
        "2. Linear and logistic regression",
        "3. Classification metrics and error analysis",
        "4. Numerical/categorical data and feature engineering",
        "5. Generalization, overfitting, and model tuning",
        "6. Build and evaluate an end-to-end ML project",
    ],
    "Neural networks and deep learning": [
        "1. Python/data and ML fundamentals",
        "2. Perceptrons, tensors, and neural network layers",
        "3. Activation functions, loss, and gradient descent",
        "4. Training loops and evaluation with PyTorch",
        "5. Embeddings and attention fundamentals",
        "6. Build and deploy a small deep learning project",
    ],
    "Embeddings and large language models": [
        "1. Python, ML, and neural network fundamentals",
        "2. Tokens, embeddings, and vector similarity",
        "3. Transformers and how LLMs generate text",
        "4. Prompting, structured output, and tool calling",
        "5. Retrieval-augmented generation and evaluation",
        "6. Build an LLM application for your goal",
    ],
    "Production AI systems": [
        "1. ML/LLM fundamentals and problem framing",
        "2. Dataset, model, and prompt evaluation",
        "3. APIs, containers, deployment, and CI/CD",
        "4. Monitoring quality, latency, cost, and drift",
        "5. Security, privacy, fairness, and responsible AI",
        "6. Ship a production-ready AI project",
    ],
    "LangChain and LangGraph application engineering": [
        "1. Python, APIs, and LLM fundamentals",
        "2. LangChain models, prompts, and structured output",
        "3. Tools, retrieval, and agent patterns",
        "4. LangGraph state, nodes, and transitions",
        "5. Persistence, human review, evaluation, and observability",
        "6. Build and deploy a production-grade graph application",
    ],
}

SOURCES = [
    ("Google Machine Learning Crash Course", "https://developers.google.com/machine-learning/crash-course"),
    ("LangChain overview", "https://docs.langchain.com/oss/python/langchain/overview"),
    ("LangGraph overview", "https://docs.langchain.com/oss/python/langgraph/overview"),
]


def build_model() -> ChatOpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file and restart the app.")

    model_kwargs: dict[str, str] = {"model": os.getenv("MODEL_NAME", "gpt-5.6-luna"), "api_key": api_key}
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        model_kwargs["base_url"] = base_url
    return ChatOpenAI(**model_kwargs)


def select_topic(state: LearningState) -> LearningState:
    return {"topic_context": TOPICS[state["topic"]]}


def create_roadmap(state: LearningState) -> LearningState:
    steps = ROADMAPS[state["topic"]]
    if state["experience"] == "Advanced":
        steps = steps[2:]
    elif state["experience"] == "Intermediate":
        steps = steps[1:]
    roadmap = "### Your ordered learning path\n" + "\n".join(f"- {step}" for step in steps)
    search_terms = [
        f"{state['topic']} full course",
        f"{state['topic']} project tutorial",
        f"{state['topic']} interview preparation",
    ]
    videos = "### Recommended YouTube learning\n" + "\n".join(
        f"- [YouTube: {term.title()}](https://www.youtube.com/results?search_query={quote_plus(term)})"
        for term in search_terms
    )
    return {"roadmap": roadmap, "videos": videos}


def create_plan(state: LearningState) -> LearningState:
    return {
        "plan": (
            f"Learner: {state['learner_type']}; experience: {state['experience']}; "
            f"goal: {state['goal']}; topic: {state['topic']}. "
            f"Topic scope: {state['topic_context']}. Ordered path: {state['roadmap']}"
        )
    }


def generate_lesson(state: LearningState) -> LearningState:
    model = build_model()
    response = model.invoke(
        [
            SystemMessage(
                content=(
                    "You are LearnAI, a practical AI tutor for working software professionals and students. "
                    "Teach accurately and concisely. Prefer concrete examples, a small exercise, and a measurable "
                    "next step. Do not invent citations; use the supplied topic scope as curriculum context."
                )
            ),
            HumanMessage(
                content=(
                    f"Create a personalized learning response from this plan:\n{state['plan']}\n\n"
                    "Return Markdown with: 1) today's objective, 2) a short explanation, 3) a small code or "
                    "practice task, 4) a 3-question knowledge check, and 5) what to learn next."
                )
            ),
        ]
    )
    return {"answer": response.content if isinstance(response.content, str) else str(response.content)}


def build_learning_graph():
    graph = StateGraph(LearningState)
    graph.add_node("select_topic", select_topic)
    graph.add_node("create_roadmap", create_roadmap)
    graph.add_node("create_plan", create_plan)
    graph.add_node("generate_lesson", generate_lesson)
    graph.add_edge(START, "select_topic")
    graph.add_edge("select_topic", "create_roadmap")
    graph.add_edge("create_roadmap", "create_plan")
    graph.add_edge("create_plan", "generate_lesson")
    graph.add_edge("generate_lesson", END)
    return graph.compile()


st.set_page_config(page_title="LearnAI", page_icon="🧭", layout="wide")
st.title("🧭 LearnAI")
st.caption("A simple LangGraph learning coach for software professionals and students")

with st.sidebar:
    st.header("Learning profile")
    learner_type = st.radio("You are a", ["Software professional", "Student"], horizontal=True)
    experience = st.selectbox("Current level", ["Beginner", "Intermediate", "Advanced"])
    topic = st.selectbox("Topic", list(TOPICS))
    goal = st.text_input("Goal", placeholder="Build an LLM app, prepare for interviews…")
    generate = st.button("Generate lesson", type="primary", use_container_width=True)
    st.divider()
    st.subheader("Curriculum sources")
    st.caption("Topic map curated from these public learning resources:")
    for name, url in SOURCES:
        st.markdown(f"- [{name}]({url})")

if not goal.strip():
    st.info("Add a goal in the sidebar, then generate a focused lesson.")
elif generate:
    with st.spinner("Running the learning graph…"):
        try:
            result = build_learning_graph().invoke(
                {
                    "learner_type": learner_type,
                    "experience": experience,
                    "goal": goal.strip(),
                    "topic": topic,
                }
            )
            st.markdown(result["roadmap"])
            st.markdown(result["videos"])
            st.divider()
            st.markdown(result["answer"])
        except Exception as exc:
            st.error(str(exc))
else:
    st.markdown(f"### Ready to learn: {topic}")
    st.write(TOPICS[topic])
    st.write("Your graph will select the topic, create an ordered path, recommend YouTube resources, and generate a lesson.")
