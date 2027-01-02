"""Unit tests for OpenAIReasoningResponsesModel request formatting."""

from __future__ import annotations

from custom_agents.openai_reasoning_responses_model import (
    OpenAIReasoningResponsesModel,
)

_SAMPLE_TOOL = {
    "name": "lookup_status",
    "description": "Look up service status.",
    "inputSchema": {
        "json": {
            "type": "object",
            "properties": {"service": {"type": "string"}},
            "additionalProperties": False,
        }
    },
}


def test_format_request_preserves_leading_developer_system_prompt_on_message_placement_models() -> (
    None
):
    """Models with message-placed system prompts keep their leading developer item."""
    system_prompt = "Follow every safety invariant and be concise."
    user_messages = [
        {"role": "user", "content": [{"text": "Check billing health."}]},
    ]

    for model_id in ("gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra"):
        model = OpenAIReasoningResponsesModel(
            client_args={"api_key": "sk-test"},
            model_id=model_id,
            stateful=False,
            use_native_token_count=False,
        )
        request = model._format_request(  # noqa: SLF001 - verifies wire format
            user_messages,
            [_SAMPLE_TOOL],
            system_prompt,
            model_state={},
        )
        assert "instructions" not in request
        assert request["input"][0] == {
            "role": "developer",
            "content": [{"type": "input_text", "text": system_prompt}],
        }
        assert request["input"][1] == {
            "role": "user",
            "content": [{"type": "input_text", "text": "Check billing health."}],
        }

    # Tool-continuation replay keeps the leading developer message ahead of replayed items.
    astra = OpenAIReasoningResponsesModel(
        client_args={"api_key": "sk-test"},
        model_id="gpt-6.2-astra",
        stateful=False,
        use_native_token_count=False,
    )
    continuation_messages = [
        {"role": "user", "content": [{"text": "Check billing health."}]},
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": "call_1",
                        "name": "lookup_status",
                        "input": {"service": "billing"},
                    }
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "call_1",
                        "status": "success",
                        "content": [{"text": "healthy"}],
                    }
                }
            ],
        },
    ]
    model_state = {
        "universal_agents_openai_reasoning_output_batches": [
            {
                "call_ids": ["call_1"],
                "output": [
                    {
                        "type": "reasoning",
                        "id": "rs_1",
                        "summary": [],
                        "encrypted_content": "enc_payload",
                    },
                    {
                        "type": "function_call",
                        "call_id": "call_1",
                        "name": "lookup_status",
                        "arguments": '{"service":"billing"}',
                    },
                ],
            }
        ]
    }
    cont_request = astra._format_request(  # noqa: SLF001
        continuation_messages,
        [_SAMPLE_TOOL],
        system_prompt,
        model_state=model_state,
    )
    assert "instructions" not in cont_request
    assert cont_request["input"][0] == {
        "role": "developer",
        "content": [{"type": "input_text", "text": system_prompt}],
    }
    assert cont_request["input"][1]["role"] == "user"
    assert cont_request["input"][2]["type"] == "reasoning"
    assert cont_request["input"][2]["encrypted_content"] == "enc_payload"
    assert cont_request["input"][3]["type"] == "function_call"
    assert cont_request["input"][4] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "healthy",
    }

    # Without a system prompt, no synthetic developer item is added.
    no_sys_request = astra._format_request(  # noqa: SLF001
        user_messages,
        [_SAMPLE_TOOL],
        None,
        model_state={},
    )
    assert "instructions" not in no_sys_request
    assert len(no_sys_request["input"]) == 1
    assert no_sys_request["input"][0]["role"] == "user"


def test_format_request_keeps_instructions_unchanged_for_instructions_models() -> None:
    """Models that use the top-level instructions field keep it without a developer message."""
    system_prompt = "Use tools carefully."
    user_messages = [
        {"role": "user", "content": [{"text": "Run status check."}]},
    ]

    for model_id in ("gpt-5", "gpt-5.6-luna"):
        model = OpenAIReasoningResponsesModel(
            client_args={"api_key": "sk-test"},
            model_id=model_id,
            stateful=False,
            use_native_token_count=False,
        )
        request = model._format_request(  # noqa: SLF001
            user_messages,
            [_SAMPLE_TOOL],
            system_prompt,
            model_state={},
        )
        assert request["instructions"] == system_prompt
        assert len(request["input"]) == 1
        assert request["input"][0] == {
            "role": "user",
            "content": [{"type": "input_text", "text": "Run status check."}],
        }
