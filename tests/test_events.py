from __future__ import annotations

from yoctoclaw.events import (
    DoneEvent,
    Event,
    TextEvent,
    ToolCallEvent,
    ToolResultEvent,
)

# ---------------------------------------------------------------------------
# 1. Default values for each event type
# ---------------------------------------------------------------------------


def test_text_event_default_content():
    """TextEvent() default content should be an empty string."""
    assert TextEvent().content == ""


def test_tool_call_event_default_name():
    """ToolCallEvent() default name should be an empty string."""
    assert ToolCallEvent().name == ""


def test_tool_call_event_default_input():
    """ToolCallEvent() default input should be an empty dict."""
    assert ToolCallEvent().input == {}


def test_tool_result_event_default_content():
    """ToolResultEvent() default content should be an empty string."""
    assert ToolResultEvent().content == ""


def test_done_event_default_new_messages():
    """DoneEvent() default new_messages should be an empty list."""
    assert DoneEvent().new_messages == []


def test_tool_call_event_default_input_is_independent_copy():
    """The input dicts of two ToolCallEvent() instances should be independent of each other."""
    a = ToolCallEvent()
    b = ToolCallEvent()
    a.input["key"] = "value"
    assert "key" not in b.input


def test_done_event_default_new_messages_is_independent_copy():
    """The new_messages lists of two DoneEvent() instances should be independent of each other."""
    a = DoneEvent()
    b = DoneEvent()
    a.new_messages.append({"role": "user"})
    assert b.new_messages == []


# ---------------------------------------------------------------------------
# 2. Events can be assigned values
# ---------------------------------------------------------------------------


def test_text_event_with_content():
    """TextEvent(content='hello') should correctly store content."""
    event = TextEvent(content="hello")
    assert event.content == "hello"


def test_tool_call_event_with_name_and_input():
    """ToolCallEvent should correctly store name and input."""
    event = ToolCallEvent(name="read_file", input={"path": "/tmp/a.txt"})
    assert event.name == "read_file"
    assert event.input == {"path": "/tmp/a.txt"}


def test_tool_result_event_with_content():
    """ToolResultEvent(content='ok') should correctly store content."""
    event = ToolResultEvent(content="ok")
    assert event.content == "ok"


def test_done_event_with_new_messages():
    """DoneEvent should correctly store the new_messages list."""
    msgs = [{"role": "assistant", "content": "hi"}]
    event = DoneEvent(new_messages=msgs)
    assert event.new_messages == msgs


# ---------------------------------------------------------------------------
# 3. Event union type — isinstance checks
# ---------------------------------------------------------------------------


def test_text_event_is_instance_of_event_types():
    """A TextEvent instance should pass isinstance(e, TextEvent)."""
    event = TextEvent(content="x")
    assert isinstance(event, TextEvent)


def test_tool_call_event_is_instance_of_event_types():
    """A ToolCallEvent instance should pass isinstance(e, ToolCallEvent)."""
    event = ToolCallEvent(name="foo")
    assert isinstance(event, ToolCallEvent)


def test_tool_result_event_is_instance_of_event_types():
    """A ToolResultEvent instance should pass isinstance(e, ToolResultEvent)."""
    event = ToolResultEvent(content="result")
    assert isinstance(event, ToolResultEvent)


def test_done_event_is_instance_of_event_types():
    """A DoneEvent instance should pass isinstance(e, DoneEvent)."""
    event = DoneEvent()
    assert isinstance(event, DoneEvent)


def test_all_event_subtypes_are_valid_event_union():
    """Instances of all four Event union subtypes should each belong to their respective correct type."""
    events: list[Event] = [
        TextEvent(content="t"),
        ToolCallEvent(name="n"),
        ToolResultEvent(content="r"),
        DoneEvent(new_messages=[]),
    ]
    types = [TextEvent, ToolCallEvent, ToolResultEvent, DoneEvent]
    for event, expected_type in zip(events, types, strict=True):
        assert isinstance(event, expected_type)
