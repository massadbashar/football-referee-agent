from dataclasses import replace

from langchain_core.messages import HumanMessage

from src.config import Settings
from src.llm.openrouter import OpenRouterClient


def test_gemma_openrouter_payload_configuration():
    settings = replace(
        Settings(),
        openrouter_api_key="test",
        openrouter_model="google/gemma-4-26b-a4b-it:free",
    )
    model = OpenRouterClient(settings).model
    payload = model._get_request_payload([HumanMessage(content="test")])

    assert payload["model"] == "google/gemma-4-26b-a4b-it:free"
    assert payload["temperature"] == 0.3
    assert payload["top_p"] == 0.95
    assert payload["extra_body"]["reasoning"] == {"max_tokens": 1024}
