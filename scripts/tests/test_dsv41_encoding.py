#!/usr/bin/env python3
"""E51: compare the mounted SGLang request path to the 1214 tokenizer. See evidence/e51.

Run inside the recipe image with the pinned tokenizer and encoding files at /ref.
No network, weights or GPU are needed. Compare IDs, not rendered strings: identical
text can turn a literal <think> in a user message into a control token.
"""
import copy
import json
from types import SimpleNamespace

from encoding import encoding as reference
from sglang.srt.entrypoints.openai import chat_encoding
from sglang.srt.entrypoints.openai.serving_chat import ChatCompletionRequest, OpenAIServingChat
from transformers import AutoTokenizer


def main():
    tokenizer = AutoTokenizer.from_pretrained('/ref', local_files_only=True)
    server = object.__new__(OpenAIServingChat)
    server.chat_encoding_spec = 'dsv41'
    server._dsv41_default_reasoning_effort = 'high'
    server._dsv41_unsupported_efforts_warned = set()
    server.template_manager = SimpleNamespace(jinja_template_content_format='openai')
    server.tokenizer_manager = SimpleNamespace(tokenizer=tokenizer, model_config=SimpleNamespace(
        hf_config=SimpleNamespace(image_token_id=tokenizer.convert_tokens_to_ids(reference.IMAGE_PLACEHOLDER))))

    marker = 'Explain <think>, ｜DSML｜ and <｜ref｜>.'
    user = {'role': 'user', 'content': marker}
    calls = [{'id': city, 'type': 'function', 'function': {
        'name': 'get_weather', 'arguments': json.dumps({'city': city})}}
        for city in ('Lisbon', 'Oslo')]
    history = [user, {'role': 'assistant', 'content': '', 'tool_calls': calls}]
    results = [{'role': 'tool', 'tool_call_id': city, 'content': [
        {'type': 'image_url', 'image_url': {'url': city}}, {'type': 'text', 'text': marker}
    ]} for city in ('Oslo', 'Lisbon')]

    for messages in ([user], [*history, *results], [user, {'role': 'assistant', 'content': marker}]):
        continuation = messages[-1]['role'] == 'assistant'
        expected = copy.deepcopy(messages)
        if continuation:
            expected[-1]['wo_eos'] = True
        prompt, media = reference.encode_messages(expected, 'chat', return_multi_modal_data=True)
        ids = reference.tokenize_prompt(prompt, tokenizer)
        request = ChatCompletionRequest(model='dsv41-flash-hybrid', messages=messages,
                                        chat_template_kwargs={'thinking': False},
                                        continue_final_message=continuation)
        rendered = server._apply_jinja_template(request, None, True)
        assert rendered.prompt_ids == ids, (messages[-1]['role'], len(rendered.prompt_ids), len(ids))
        assert (rendered.image_data or []) == [item['url'] for item in media['images']]
        if len(messages) == 1:
            assert chat_encoding.encode_simple_chat(tokenizer=tokenizer, spec='dsv41',
                                                    messages=messages, thinking_mode='chat') == ids
    print('E51: literal text, reversed tool images and assistant continuation match 1214')


if __name__ == '__main__':
    main()
