"""Explicit dummy model routes for offline tests; never used by the Bot."""

TEST_MODEL_ENV = {
    "PLANNER_DECISION_MODEL": "",
    "MODEL_SEARCH": "dashscope:test-search",
    "MODEL_VISION": "google:gemma-test",
    "MODEL_TTS": "google:test-tts",
    "MODEL_IMAGE_GEN": "cliproxyapi:gpt-image-test",
    "MODEL_CHAT": "openai:test-chat",
    "MODEL_PLANNER": "openai:test-planner",
    "MODEL_PARTICIPATION": "openai:test-participation",
    "MODEL_MEMORY": "openai:test-memory",
    "MODEL_GENERAL": "cliproxyapi:test-general | openai:test-fallback",
}
