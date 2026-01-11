"""
Utility functions for converting between LangChain and LiteLLM message formats.
"""
import json
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage


def convert_langchain_to_litellm_messages(messages: list) -> list:
    """Convert LangChain messages to LiteLLM/OpenAI format.

    Args:
        messages: List of LangChain messages

    Returns:
        List of messages in OpenAI format
    """
    litellm_messages = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            litellm_messages.append({"role": "system", "content": msg.content})
        elif isinstance(msg, HumanMessage):
            litellm_messages.append({"role": "user", "content": msg.content})
        elif isinstance(msg, ToolMessage):
            # Handle tool response messages
            litellm_messages.append({
                "role": "tool",
                "tool_call_id": msg.tool_call_id,
                "content": msg.content
            })
        elif isinstance(msg, AIMessage):
            # Handle AI/assistant messages
            msg_dict = {"role": "assistant"}
            if msg.content:
                msg_dict["content"] = msg.content
            if hasattr(msg, 'tool_calls') and msg.tool_calls:
                # Convert LangChain tool calls to OpenAI format
                msg_dict["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["args"])
                        }
                    }
                    for tc in msg.tool_calls
                ]
            litellm_messages.append(msg_dict)
        else:
            # Fallback for any other message type
            litellm_messages.append({"role": "assistant", "content": str(msg.content)})

    return litellm_messages


def convert_litellm_to_langchain_message(response_message) -> AIMessage:
    """Convert LiteLLM/OpenAI response message to LangChain AIMessage.

    Args:
        response_message: LiteLLM response message object

    Returns:
        LangChain AIMessage
    """
    ai_message_kwargs = {
        "content": response_message.content or "",
    }

    # Add tool calls if present
    if hasattr(response_message, "tool_calls") and response_message.tool_calls:
        ai_message_kwargs["tool_calls"] = [
            {
                "name": tc.function.name,
                "args": json.loads(tc.function.arguments) if tc.function.arguments else {},
                "id": tc.id,
            }
            for tc in response_message.tool_calls
        ]

    return AIMessage(**ai_message_kwargs)
