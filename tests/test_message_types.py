import json
import os
import sys

import pytest
from pydantic import ValidationError

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from custom_messages.contracts.control_v1 import AgentStatus
from custom_messages.contracts.envelope_v1 import CommsMessage, MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task, TaskAnswer
from custom_messages.enums import MessageMetaType
from custom_messages.schema import generate_all_schemas


class TestMessageSerialization:
    """Unit tests for serialization and deserialization of all content types."""

    def test_schema_generation(self):
        """Test the schema generation utility."""
        comms_schemas = generate_all_schemas()
        assert comms_schemas is not None
        assert "MessageEnvelope" in comms_schemas

        envelope_schema = generate_all_schemas(target_class=CommsMessage)
        assert envelope_schema is not None
        assert "CommsMessage" in envelope_schema


    def test_message_envelope_union_serialization(self):
        """Test that CommsMessage union deserializes to the correct content type."""
        task = Task(task_type=MessageMetaType.REQUEST, problem_statement="Test")
        envelope = MessageEnvelope(
            msg_header=MessageHeader(to_routing_path="test_q", agent_signature=""),
            msg_meta=MessageMeta(from_agent_name="TestAgent"),
            msg_content=task
        )

        json_str = envelope.model_dump_json()
        restored = MessageEnvelope.model_validate_json(json_str)

        assert isinstance(restored.msg_content, Task)
        assert restored.msg_header.to_routing_path == "test_q"
        assert restored.msg_meta.from_agent_name == "TestAgent"


class TestEnumValidation:
    """Unit tests for Pydantic Enum validation."""

    def test_invalid_enum_raises(self):
        """Verify invalid enum values raise validation errors."""
        with pytest.raises(ValidationError):
            Task(task_type="INVALID_TYPE") # MessageMetaType

        with pytest.raises(ValidationError):
            AgentStatus(
                named_agent_type="Agent",
                self_id="123",
                is_paused=False,
                is_executing=False,
                is_busy=False,
                name="Agent",
                agent_role="Role",
                status_type="INVALID"
            )


class TestEdgeCases:
    """Unit tests for edge cases in message processing."""


    def test_deep_nesting(self):
        """Test deeply nested objects."""
        answer = TaskAnswer(answer="Nested")
        task = Task(task_type=MessageMetaType.RESPONSE, answer=answer)
        scheduled = ScheduledMessage(payload=task, interval_ms=1000)
        env = MessageEnvelope(msg_content=scheduled, msg_header=MessageHeader(agent_signature=""))

        json_str = env.model_dump_json()
        restored = MessageEnvelope.model_validate_json(json_str)

        assert isinstance(restored.msg_content, ScheduledMessage)
        assert isinstance(restored.msg_content.payload, Task)
        assert isinstance(restored.msg_content.payload.answer, TaskAnswer)
        assert restored.msg_content.payload.answer.answer == "Nested"


class TestMalformedMessages:
    """Unit tests for handling invalid or malformed envelope data."""

    def test_raw_invalid_json(self):
        """Verify a completely malformed JSON message doesn't crash the decoder but fails cleanly."""
        with pytest.raises(Exception):
            MessageEnvelope.model_validate_json("{invalid_json")

    def test_valid_json_invalid_schema(self):
        """Verify a valid JSON object without the required CommsMessage structure fails validation."""
        bad_data = {"random_key": "random_value"}
        with pytest.raises(ValidationError):
            MessageEnvelope.model_validate_json(json.dumps(bad_data))
