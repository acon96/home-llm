"""Defines the base logic for exposing a local LLM as an entity."""
from __future__ import annotations

import csv
import logging
import os
import random
from enum import Enum, auto
from typing import Literal, Any, List, Dict, Optional, Sequence, Tuple, AsyncIterator, Generator, AsyncGenerator
from dataclasses import dataclass

from homeassistant.components import conversation
from homeassistant.components.homeassistant.exposed_entities import async_should_expose
from homeassistant.config_entries import ConfigEntry, ConfigSubentry
from homeassistant.const import MATCH_ALL, CONF_LLM_HASS_API
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import template, entity_registry as er, llm, \
    area_registry as ar, device_registry as dr, entity
from homeassistant.util import color

from .utils import closest_color, parse_raw_tool_call, flatten_vol_schema, tool_result_data, MalformedToolCallException
from .const import (
    CONF_CHAT_MODEL,
    ESTIMATED_CHARS_PER_TOKEN,
    CONF_SELECTED_LANGUAGE,
    CONF_EXTRA_ATTRIBUTES_TO_EXPOSE,
    CONF_USE_IN_CONTEXT_LEARNING_EXAMPLES,
    CONF_IN_CONTEXT_EXAMPLES_FILE,
    CONF_NUM_IN_CONTEXT_EXAMPLES,
    CONF_THINKING_PREFIX,
    CONF_THINKING_SUFFIX,
    CONF_TOOL_CALL_PREFIX,
    CONF_TOOL_CALL_SUFFIX,
    CONF_ENABLE_LEGACY_TOOL_CALLING,
    CONF_ENABLE_STREAMING,
    DEFAULT_EXTRA_ATTRIBUTES_TO_EXPOSE,
    DEFAULT_USE_IN_CONTEXT_LEARNING_EXAMPLES,
    DEFAULT_IN_CONTEXT_EXAMPLES_FILE,
    DEFAULT_NUM_IN_CONTEXT_EXAMPLES,
    DOMAIN,
    DEFAULT_THINKING_PREFIX,
    DEFAULT_THINKING_SUFFIX,
    DEFAULT_TOOL_CALL_PREFIX,
    DEFAULT_TOOL_CALL_SUFFIX,
    DEFAULT_ENABLE_LEGACY_TOOL_CALLING,
    DEFAULT_ENABLE_STREAMING,
)

_LOGGER = logging.getLogger(__name__)

type LocalLLMConfigEntry = ConfigEntry[LocalLLMClient]


@dataclass(kw_only=True)
class TextGenerationResult:
    response: Optional[str] = None
    stop_reason: Optional[str] = None
    tool_calls: Optional[List[llm.ToolInput]] = None
    response_streamed: bool = False
    raise_error: bool = False
    error_msg: Optional[str] = None

class StreamState(Enum):
    """States for the streaming block parser in _async_stream_parse_completion."""
    SPEECH = auto()
    THINKING = auto()
    TOOL_CALL = auto()


class LocalLLMClient:
    """Base Local LLM conversation agent."""

    hass: HomeAssistant
    in_context_examples: Optional[List[Dict[str, str]]]

    def __init__(self, hass: HomeAssistant, client_options: dict[str, Any]) -> None:
        self.hass = hass

        self.in_context_examples = None
        if client_options.get(CONF_USE_IN_CONTEXT_LEARNING_EXAMPLES, DEFAULT_USE_IN_CONTEXT_LEARNING_EXAMPLES):
            icl_examples_filename = client_options.get(CONF_IN_CONTEXT_EXAMPLES_FILE, DEFAULT_IN_CONTEXT_EXAMPLES_FILE)
            if icl_examples_filename:
                self._load_icl_examples(icl_examples_filename)

    @staticmethod
    def get_name(client_options: dict[str, Any]):
        raise NotImplementedError()

    def _load_icl_examples(self, filename: str):
        """Load info used for generating in context learning examples"""
        try:
            icl_filename = os.path.join(os.path.dirname(__file__), filename)

            with open(icl_filename, encoding="utf-8-sig") as f:
                self.in_context_examples = list(csv.DictReader(f))

                if set(self.in_context_examples[0].keys()) != set(["type", "request", "tool", "response" ]):
                    raise Exception("ICL csv file did not have 2 columns: service & response")

            if len(self.in_context_examples) == 0:
                _LOGGER.warning(f"There were no in context learning examples found in the file '{filename}'!")
                self.in_context_examples = None
            else:
                _LOGGER.debug(f"Loaded {len(self.in_context_examples)} examples for ICL")
        except Exception:
            _LOGGER.exception("Failed to load in context learning examples!")
            self.in_context_examples = None
    
    def _update_options(self, entity_options: Dict[str, Any]):
        if entity_options.get(CONF_LLM_HASS_API):
            self._attr_supported_features = (
                conversation.ConversationEntityFeature.CONTROL
            )

        if entity_options.get(CONF_USE_IN_CONTEXT_LEARNING_EXAMPLES, DEFAULT_USE_IN_CONTEXT_LEARNING_EXAMPLES):
            self._load_icl_examples(entity_options.get(CONF_IN_CONTEXT_EXAMPLES_FILE, DEFAULT_IN_CONTEXT_EXAMPLES_FILE))
        else:
            self.in_context_examples = None

    @staticmethod
    async def async_validate_connection(hass: HomeAssistant, user_input: Dict[str, Any]) -> str | None:
        """Validate connection to the backend. Implemented by sub-classes"""
        return None

    async def async_validate_startup(self, entry: LocalLLMConfigEntry | None = None) -> None:
        """Validate backend startup prerequisites before entity platforms are set up."""
        return None

    def _load_model(self, entity_options: dict[str, Any]) -> None:
        """Load the model on the backend. Implemented by sub-classes"""
        pass

    async def _async_load_model(self, entity_options: dict[str, Any]) -> None:
        """Default implementation is to call _load_model() which probably does blocking stuff"""
        await self.hass.async_add_executor_job(
            self._load_model, entity_options
        )

    def _unload_model(self, entity_options: dict[str, Any]) -> None:
        """Unload the model to free up space on the backend. Implemented by sub-classes"""
        pass

    async def _async_unload_model(self, entity_options: dict[str, Any]) -> None:
        """Default implementation is to call _unload_model() which probably does blocking stuff"""
        await self.hass.async_add_executor_job(
            self._unload_model, entity_options
        )

    def _supports_vision(self, entity_options: dict[str, Any]) -> bool:
        """Determine if the backend supports vision inputs. Implemented by sub-classes"""
        return False
    
    def _generate_stream(self, conversation: List[conversation.Content], llm_api: llm.APIInstance | None, agent_id: str, entity_options: dict[str, Any]) -> AsyncGenerator[TextGenerationResult, None]:
        """Async generator for streaming responses. Subclasses should implement."""
        raise NotImplementedError()

    async def _generate(self, conversation: List[conversation.Content], llm_api: llm.APIInstance | None, agent_id: str, entity_options: dict[str, Any]) -> TextGenerationResult:
        """Call the backend to generate a response from the conversation."""
        if self._supports_streaming(entity_options):
            return await self._collect_result_stream(self._generate_stream(conversation, llm_api, agent_id, entity_options))

        raise NotImplementedError()

    def _supports_streaming(self, entity_options: dict[str, Any]) -> bool:
        enable_streaming = entity_options.get(
            CONF_ENABLE_STREAMING,
            DEFAULT_ENABLE_STREAMING,
        )

        return bool(getattr(self, "_attr_supports_streaming", False)) and bool(enable_streaming)

    async def _collect_result_stream(
        self, result: AsyncIterator[TextGenerationResult]
    ) -> TextGenerationResult:
        full_response = ""
        tool_calls: list[llm.ToolInput] = []

        async for chunk in result:
            if chunk.response:
                full_response += chunk.response
            if chunk.tool_calls:
                tool_calls.extend(chunk.tool_calls)

        return TextGenerationResult(
            response=full_response,
            tool_calls=tool_calls or None,
        )

    async def _async_generate(self, conv: List[conversation.Content], agent_id: str, chat_log: conversation.chat_log.ChatLog, entity_options: dict[str, Any]):
        """Default implementation chooses streaming/non-stream generation based on options."""
        if self._supports_streaming(entity_options):
            return await self._transform_result_stream(self._generate_stream(conv, chat_log.llm_api, agent_id, entity_options), agent_id, chat_log)
        
        # Fallback to "blocking" generate
        blocking_result = await self._generate(conv, chat_log.llm_api, agent_id, entity_options)

        async def async_iterator():
            yield conversation.AssistantContentDeltaDict(role="assistant")
            yield conversation.AssistantContentDeltaDict(
                content=blocking_result.response,
                tool_calls=blocking_result.tool_calls
            )

        return chat_log.async_add_delta_content_stream(agent_id, stream=async_iterator())
    
    async def async_get_available_models(self) -> List[str]:
        """Return a list of available models. Implemented by sub-classes"""
        raise NotImplementedError()

    def _warn_context_size(self, model: str, context_size: int):
        num_entities = len(self._async_get_exposed_entities())
        _LOGGER.error("There were too many entities exposed when attempting to generate a response for " +
                      f"{model} and it exceeded the context size for the model. " +
                      f"Please reduce the number of entities exposed ({num_entities}) or increase the model's context size ({context_size})")
        
    @staticmethod
    def _message_text(content: Sequence[conversation.Content]) -> str:
        """Everything a backend has to spend prompt tokens on for these messages."""
        parts: List[str] = []
        for item in content:
            parts.append(str(getattr(item, "content", "") or ""))
            for tool_call in getattr(item, "tool_calls", None) or []:
                parts.append(tool_call.tool_name)
                parts.append(str(tool_call.tool_args))

            if isinstance(item, conversation.ToolResultContent):
                parts.append(str(tool_result_data(item)))

        return "".join(parts)

    def _count_tokens(self, content: Sequence[conversation.Content], entity_options: Dict[str, Any]) -> int:
        """Estimate how large these messages are to the backend.

        Home LLM trims a conversation to the model context before every request, and an estimate is close
        enough to do that with. Backends holding a tokenizer of their own override this because theirs is
        the size that actually makes a request fail.
        """
        return len(self._message_text(content)) // ESTIMATED_CHARS_PER_TOKEN

    async def _transform_result_stream(
        self,
        result: AsyncIterator[TextGenerationResult],
        agent_id: str,
        chat_log: conversation.chat_log.ChatLog,
    ):
        malformed_calls: list[MalformedToolCallException] = []

        async def async_iterator():
            yield conversation.AssistantContentDeltaDict(role="assistant")
            try:
                async for input_chunk in result:
                    _LOGGER.debug("Received chunk: %s", input_chunk)

                    tool_calls = input_chunk.tool_calls
                    if tool_calls and not chat_log.llm_api:
                        raise HomeAssistantError("Model attempted to call a tool but no LLM API was provided")

                    yield conversation.AssistantContentDeltaDict(
                        content=input_chunk.response,
                        tool_calls=tool_calls 
                    )
            except MalformedToolCallException as err:
                # A malformed tool call must not abort the stream: valid calls parsed
                # before it are already running in the chat log, and Home Assistant only
                # commits the pending assistant message and records the tool results when
                # the input stream ends. Defer the error until the stream has drained so
                # the retry loop can ask the model to correct itself with the executed
                # calls and their results still in the history (issue #423).
                malformed_calls.append(err)

        async def stream_with_deferred_malformed_calls():
            async for message in chat_log.async_add_delta_content_stream(agent_id, stream=async_iterator()):
                yield message
            if malformed_calls:
                raise malformed_calls[0]

        return stream_with_deferred_malformed_calls()
        
    async def _async_stream_parse_completion(
            self, 
            llm_api: llm.APIInstance | None, 
            agent_id: str,
            entity_options: Dict[str, Any],
            next_token: Optional[Generator[Tuple[Optional[str], Optional[Sequence[str | dict]]]]] = None,
            anext_token: Optional[AsyncGenerator[Tuple[Optional[str], Optional[Sequence[str | dict]]]]] = None,
        ) -> AsyncGenerator[TextGenerationResult, None]:
        """Parse streaming completion with tool calls from the backend. Accepts either a sync or async token generator."""
        think_prefix = entity_options.get(CONF_THINKING_PREFIX, DEFAULT_THINKING_PREFIX)
        think_suffix = entity_options.get(CONF_THINKING_SUFFIX, DEFAULT_THINKING_SUFFIX)
        tool_prefix = entity_options.get(CONF_TOOL_CALL_PREFIX, DEFAULT_TOOL_CALL_PREFIX)
        tool_suffix = entity_options.get(CONF_TOOL_CALL_SUFFIX, DEFAULT_TOOL_CALL_SUFFIX)

        token_generator = None
        if next_token:
            async def async_generator_wrapper() -> AsyncGenerator[Tuple[Optional[str], Optional[List]]]:
                try:
                    result = (None, None)
                    while result:
                        result = await self.hass.async_add_executor_job(lambda: next(next_token, None))
                        if result and (result[0] or result[1]):
                            yield result
                except StopIteration:
                    return
            token_generator = async_generator_wrapper()
        elif anext_token:
            token_generator = anext_token

        if not token_generator:
            raise Exception("Either next_token or anext_token must be provided")

        # we accumulate text into `buf` and scan for delimiters.  
        # The match on state keeps each state's logic self-contained.
        state = StreamState.SPEECH
        buf = "" # running text buffer for cross-token delimiter detection
        tool_buf = "" # accumulated content inside a tool-call block

        async for chunk in token_generator:
            tool_calls: Optional[List[str | dict]]
            content, tool_calls = chunk

            if not tool_calls:
                tool_calls = []

            result = TextGenerationResult(
                response=None,
                response_streamed=True,
                tool_calls=None
            )
            if content:
                buf += content

                # Process the buffer based on current state
                match state:
                    case StreamState.THINKING:
                        if think_suffix in buf:
                            _LOGGER.debug("Exiting thinking block")
                            # discard everything up to and including the suffix
                            suffix_end = buf.find(think_suffix) + len(think_suffix)
                            buf = buf[suffix_end:]
                            state = StreamState.SPEECH
                            # fall through to SPEECH processing below
                        else:
                            # suppress all output while thinking
                            # keep only a tail long enough to detect a split suffix
                            keep = max(0, len(buf) - len(think_suffix))
                            buf = buf[keep:]

                    case StreamState.TOOL_CALL:
                        if tool_suffix in buf:
                            suffix_pos = buf.find(tool_suffix)
                            tool_buf += buf[:suffix_pos]
                            buf = buf[suffix_pos + len(tool_suffix):]
                            tool_block = tool_buf.strip()
                            _LOGGER.debug("Raw tool block extracted: %s", tool_block)
                            tool_calls.append(tool_block)
                            tool_buf = ""
                            state = StreamState.SPEECH
                            # fall through to SPEECH processing below
                        else:
                            # accumulate into tool buffer, keep tail for split suffix detection
                            safe = max(0, len(buf) - len(tool_suffix))
                            tool_buf += buf[:safe]
                            buf = buf[safe:]

                    case StreamState.SPEECH:
                        pass  # handled below

                # In SPEECH state (either originally or after exiting think/tool),
                # check for new block delimiters
                if state == StreamState.SPEECH:
                    # Check for thinking prefix
                    if think_prefix in buf:
                        prefix_pos = buf.find(think_prefix)
                        speech = buf[:prefix_pos]
                        buf = buf[prefix_pos + len(think_prefix):]
                        _LOGGER.debug("Entering thinking block")
                        state = StreamState.THINKING
                        if speech.strip():
                            result.response = speech

                    # Check for tool prefix
                    elif tool_prefix in buf:
                        prefix_pos = buf.find(tool_prefix)
                        speech = buf[:prefix_pos]
                        after_prefix = buf[prefix_pos + len(tool_prefix):]

                        if tool_suffix in after_prefix:
                            # both prefix and suffix in the buffer — extract inline
                            suffix_pos = after_prefix.find(tool_suffix)
                            tool_block = after_prefix[:suffix_pos].strip()
                            _LOGGER.debug("Raw tool block extracted (single token): %s", tool_block)
                            tool_calls.append(tool_block)
                            buf = after_prefix[suffix_pos + len(tool_suffix):]
                        else:
                            _LOGGER.debug("Entering tool call block")
                            state = StreamState.TOOL_CALL
                            tool_buf = after_prefix
                            buf = ""

                        if speech.strip():
                            result.response = speech

                    else:
                        # No delimiter found — emit text, but hold back any
                        # tail that is an actual prefix of a delimiter so we
                        # can detect delimiters split across tokens.
                        delimiters = (think_prefix, tool_prefix)
                        hold = 0
                        for i in range(1, len(buf) + 1):
                            tail = buf[-i:]
                            if any(d.startswith(tail) for d in delimiters):
                                hold = i
                        safe = len(buf) - hold
                        if safe > 0:
                            result.response = buf[:safe]
                            buf = buf[safe:]
            # Parse any structured tool calls remaining in this chunk
            parsed_tool_calls: list[llm.ToolInput] = []
            if tool_calls:
                if not llm_api:
                    _LOGGER.warning("Model attempted to call a tool but no LLM API was provided, ignoring tool calls")
                else:
                    for raw_tool_call in tool_calls:
                        if isinstance(raw_tool_call, str):
                            tool_call, to_say = parse_raw_tool_call(raw_tool_call, agent_id)
                        else:
                            # try multiple dict key names
                            function_content = raw_tool_call.get("function") or raw_tool_call.get("function_call") or raw_tool_call.get("tool")
                            if not function_content:
                                if "name" in raw_tool_call:
                                    function_content = raw_tool_call
                                else:
                                    _LOGGER.warning("Received tool call dict without 'function', 'function_call' or 'tool' key: %s", raw_tool_call)
                                    continue
                            tool_call, to_say = parse_raw_tool_call(function_content, agent_id)

                        if tool_call:
                            _LOGGER.debug("Tool call parsed: %s", tool_call)
                            parsed_tool_calls.append(tool_call)
                        if to_say:
                            result.response = to_say

            if parsed_tool_calls:
                result.tool_calls = parsed_tool_calls

            if state == StreamState.SPEECH or result.tool_calls:
                yield result

        # Flush any held-back speech text
        if state == StreamState.SPEECH and buf.strip():
            yield TextGenerationResult(response=buf, response_streamed=True, tool_calls=None)

        # Flush unclosed tool call (tool_suffix used as stop token can omit it)
        tool_block = (tool_buf + buf).strip()
        if state == StreamState.TOOL_CALL and tool_block:
            _LOGGER.debug("Raw tool block extracted at end: %s", tool_block)
            tool_call, to_say = parse_raw_tool_call(tool_block, agent_id)
            if tool_call:
                _LOGGER.debug("Tool call parsed at end: %s", tool_call)
                yield TextGenerationResult(
                    response=to_say,
                    response_streamed=True,
                    tool_calls=[tool_call]
                )
    
    def _async_get_all_exposed_domains(self) -> list[str]:
        """Gather all exposed domains"""
        domains = set()
        for state in self.hass.states.async_all():
            if async_should_expose(self.hass, conversation.DOMAIN, state.entity_id):
                domains.add(state.domain)

        return list(domains)

    def _async_get_exposed_entities(self) -> dict[str, dict[str, Any]]:
        """Gather exposed entity states"""
        entity_states: dict[str, dict] = {}
        entity_registry = er.async_get(self.hass)
        device_registry = dr.async_get(self.hass)
        area_registry = ar.async_get(self.hass)

        for state in self.hass.states.async_all():
            if not async_should_expose(self.hass, conversation.DOMAIN, state.entity_id):
                continue

            entity = entity_registry.async_get(state.entity_id)
            device = None
            if entity and entity.device_id:
                device = device_registry.async_get(entity.device_id)

            attributes = dict(state.attributes)
            attributes["state"] = state.state

            if entity:
                if entity.aliases:
                    attributes["aliases"] = er.async_get_entity_aliases(
                        self.hass, entity
                    )

                if entity.unit_of_measurement:
                    attributes["state"] = attributes["state"] + " " + entity.unit_of_measurement

            # area could be on device or entity. prefer device area
            area_id = None
            if device and device.area_id:
                area_id = device.area_id
            if entity and entity.area_id:
                area_id = entity.area_id

            if area_id:
                area = area_registry.async_get_area(area_id)
                if area:
                    attributes["area_id"] = area.id
                    attributes["area_name"] = area.name

            entity_states[state.entity_id] = attributes

        return entity_states

    def _generate_icl_examples(self, num_examples, entity_names):
        entity_names = entity_names[:]
        entity_domains = set([x.split(".")[0] for x in entity_names])

        area_registry = ar.async_get(self.hass)
        all_areas = list(area_registry.async_list_areas())

        if not self.in_context_examples:
            _LOGGER.warning(f"Attempted to generate {num_examples} ICL examples for conversation, but none are available!")
            return []
        
        in_context_examples = [
            x for x in self.in_context_examples
            if x["type"] in entity_domains
        ]

        random.shuffle(in_context_examples)
        random.shuffle(entity_names)

        num_examples_to_generate = min(num_examples, len(in_context_examples))
        if num_examples_to_generate < num_examples:
            _LOGGER.warning(f"Attempted to generate {num_examples} ICL examples for conversation, but only {len(in_context_examples)} are available!")

        examples = []
        for _ in range(num_examples_to_generate):
            chosen_example = in_context_examples.pop()
            request = chosen_example["request"]
            response = chosen_example["response"]

            random_device = [ x for x in entity_names if x.split(".")[0] == chosen_example["type"] ][0]
            random_area = random.choice(all_areas).name
            random_brightness = round(random.random(), 2)
            random_color = random.choice(list(color.COLORS.keys()))

            tool_arguments = {}

            if "<area>" in request:
                request = request.replace("<area>", random_area)
                response = response.replace("<area>", random_area)
                tool_arguments["area"] = random_area

            if "<name>" in request:
                request = request.replace("<name>", random_device)
                response = response.replace("<name>", random_device)
                tool_arguments["name"] = random_device

            if "<brightness>" in request:
                request = request.replace("<brightness>", str(random_brightness))
                response = response.replace("<brightness>", str(random_brightness))
                tool_arguments["brightness"] = random_brightness

            if "<color>" in request:
                request = request.replace("<color>", random_color)
                response = response.replace("<color>", random_color)
                tool_arguments["color"] = random_color

            examples.append({
                "request": request,
                "response": response,
                "tool": {
                    "name": chosen_example["tool"],
                    "arguments": tool_arguments
                }
            })

        return examples

    def _generate_system_prompt(self, prompt_template: str, llm_api: llm.APIInstance | None, entity_options: Dict[str, Any], unauthorized_apis: Sequence[llm.API] | None = None) -> str:
        """Generate the system prompt with current entity states"""
        entities_to_expose = self._async_get_exposed_entities()

        extra_attributes_to_expose = entity_options.get(CONF_EXTRA_ATTRIBUTES_TO_EXPOSE, DEFAULT_EXTRA_ATTRIBUTES_TO_EXPOSE)
        tool_call_prefix = entity_options.get(CONF_TOOL_CALL_PREFIX, DEFAULT_TOOL_CALL_PREFIX)
        tool_call_suffix = entity_options.get(CONF_TOOL_CALL_SUFFIX, DEFAULT_TOOL_CALL_SUFFIX)

        def expose_attributes(attributes: dict[str, Any]) -> list[str]:
            result = []
            for attribute_name in extra_attributes_to_expose:
                if attribute_name not in attributes:
                    continue

                # _LOGGER.debug(f"{attribute_name} = {attributes[attribute_name]}")

                value = attributes[attribute_name]
                if value is not None:
                    # try to apply unit if present
                    unit_suffix = attributes.get(f"{attribute_name}_unit")
                    if unit_suffix:
                        value = f"{value} {unit_suffix}"
                    elif attribute_name == "temperature":
                        # try to get unit or guess otherwise
                        suffix = "F" if value > 50 else "C"
                        value = F"{int(value)} {suffix}"
                    elif attribute_name == "rgb_color":
                        value = F"{closest_color(value)} {value}"
                    elif attribute_name == "volume_level":
                        value = f"vol={int(value*100)}"
                    elif attribute_name == "brightness":
                        value = f"{int(value/255*100)}%"
                    elif attribute_name == "humidity":
                        value = f"{value}%"

                    result.append(str(value))
            return result

        devices = []
        formatted_devices = ""

        # expose devices and their alias as well
        for name, attributes in entities_to_expose.items():
            state = attributes["state"]
            exposed_attributes = expose_attributes(attributes)
            str_attributes = ";".join([state] + exposed_attributes)

            formatted_devices = formatted_devices + f"{name} '{attributes.get('friendly_name')}' = {str_attributes}\n"
            devices.append({
                "entity_id": name,
                "name": attributes.get('friendly_name'),
                "state": state,
                "attributes": exposed_attributes,
                "area_name": attributes.get("area_name"),
                "area_id": attributes.get("area_id"),
                "is_alias": False
            })
            if "aliases" in attributes:
                for alias in attributes["aliases"]:
                    formatted_devices = formatted_devices + f"{name} '{alias}' = {str_attributes}\n"
                    devices.append({
                        "entity_id": name,
                        "name": alias,
                        "state": state,
                        "attributes": exposed_attributes,
                        "area_name": attributes.get("area_name"),
                        "area_id": attributes.get("area_id"),
                        "is_alias": True
                    })

        render_variables = {
            "devices": devices,
            "formatted_devices": formatted_devices,
            "response_examples": [],
            "tool_call_prefix": tool_call_prefix,
            "tool_call_suffix": tool_call_suffix,
            "ha_name": self.hass.config.location_name,
            # Home Assistant would append these tool instructions to the prompt itself. The prompt stays
            # under the user's control, so they only appear where the template asks for them.
            "llm_api_instructions": llm_api.api_prompt if llm_api else "",
        }

        # APIs the current user is not allowed to use were dropped from the instance before it got here.
        # The note rides along with the API instructions so the prompt template decides where it shows up,
        # and the model learns that the missing tools exist but are off limits instead of just not seeing them.
        if unauthorized_apis:
            omitted_names = ", ".join(api.name for api in unauthorized_apis)
            note = f"Note: The following LLM APIs are not available to the current user because they require administrator access: {omitted_names}."
            render_variables["llm_api_instructions"] = f"{render_variables['llm_api_instructions']}\n\n{note}" if render_variables["llm_api_instructions"] else note

        if llm_api:
            tools = []
            for tool in llm_api.tools:
                tools.append(f"{tool.name}({','.join(flatten_vol_schema(tool.parameters))})")
            render_variables["tools"] = tools
            render_variables["formatted_tools"] = ", ".join(tools)
        else:
            message = "No tools were provided. If the user requests you interact with a device, tell them you are unable to do so."
            render_variables["tools"] = [message]
            render_variables["formatted_tools"] = message

        # only pass examples if there are loaded examples + an API was exposed
        if self.in_context_examples and llm_api:
            num_examples = int(entity_options.get(CONF_NUM_IN_CONTEXT_EXAMPLES, DEFAULT_NUM_IN_CONTEXT_EXAMPLES))
            render_variables["response_examples"] = self._generate_icl_examples(num_examples, list(entities_to_expose.keys()))

        return template.Template(prompt_template, self.hass).async_render(
            render_variables,
            parse_result=False,
        )


class LocalLLMEntity(entity.Entity):
    """Base LLM Entity"""
    hass: HomeAssistant
    client: LocalLLMClient
    entry_id: str
    in_context_examples: Optional[List[Dict[str, str]]]

    _attr_has_entity_name = True

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry, subentry: ConfigSubentry, client: LocalLLMClient) -> None:
        """Initialize the agent."""
        self._attr_name = subentry.title
        self._attr_unique_id = subentry.subentry_id
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            model=subentry.data.get(CONF_CHAT_MODEL),
            entry_type=dr.DeviceEntryType.SERVICE,
        )

        self.hass = hass
        self.entry_id = entry.entry_id
        self.subentry_id = subentry.subentry_id
        self.client = client

        # create update handler
        self.async_on_remove(entry.add_update_listener(self._async_update_options))

    async def _async_update_options(self, hass: HomeAssistant, config_entry: LocalLLMConfigEntry):
        for subentry in config_entry.subentries.values():
            # handle subentry updates, but only invoke for this entity
            if subentry.subentry_id == self.subentry_id:
                await hass.async_add_executor_job(self.client._update_options, self.runtime_options)

    @property
    def entry(self) -> ConfigEntry:
        try:
            return self.hass.data[DOMAIN][self.entry_id]
        except KeyError as ex:
            raise Exception("Attempted to use self.entry during startup.") from ex

    @property
    def subentry(self) -> ConfigSubentry:
        try:
            return self.entry.subentries[self.subentry_id]
        except KeyError as ex:
            raise Exception("Attempted to use self.subentry during startup.") from ex
        
    @property
    def runtime_options(self) -> dict[str, Any]:
        """Return the runtime options for this entity."""
        return {**self.entry.options, **self.subentry.data}

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Return a list of supported languages."""
        return self.entry.options.get(CONF_SELECTED_LANGUAGE, MATCH_ALL)