
# Model Regression Detection System — Phase 1

LLM-powered customer support email classifier with versioned prompts,
built as the foundation for a future regression-detection eval pipeline.

## Setup
\```
python -m pip install -r requirements.txt
cp .env.example .env   # add your GEMINI_API_KEY
python main.py
\```

## Structure
- `prompts/` — versioned prompt YAML files
- `src/config/` — PromptConfig loader
- `src/schemas/` — EmailClassification Pydantic schema
- `src/llm/` — Gemini API client
- `src/classifiers/` — EmailClassifier orchestration
