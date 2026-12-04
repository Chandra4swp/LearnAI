# LearnAI

A small local learning platform built with **LangChain**, **LangGraph**, and **Streamlit**. It is designed for software professionals and students.

## Run locally

1. Create a virtual environment and install dependencies:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and set `OPENAI_API_KEY`. The default model is `gpt-5.6-luna`; override it with `MODEL_NAME` if your provider uses a different identifier. Set `OPENAI_BASE_URL` when using an OpenAI-compatible local/proxy endpoint.

3. Start the app:

   ```powershell
   streamlit run app.py
   ```

4. Open <http://localhost:8501>.

## Graph

`select_topic` -> `create_roadmap` -> `create_plan` -> `generate_lesson`

The roadmap is ordered by prerequisites and shortened for intermediate or advanced learners. Each generated response also includes YouTube search links tailored to the selected topic and goal, so results stay current rather than relying on hard-coded videos that may disappear.

The topic catalog is based on the public [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course), [LangChain overview](https://docs.langchain.com/oss/python/langchain/overview), and [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview).
