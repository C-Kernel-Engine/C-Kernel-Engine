"""Shared publisher wire examples for native and Python HTTP tests."""
from pathlib import Path

TEMPLATE = (Path(__file__).parent / "fixtures/muse_glimmer_publisher_chat_template.jinja").read_text()
TOKENS = {"bos_token": "<|begin_of_text|>", "eos_token": "<|end_of_text|>"}
TOOL = {"type": "function", "name": "read_file", "description": "Read a file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"],
}}
CALL = (' to=self<|message|>Read it first.<|eom|>'
        '<|start|>assistant to=read_file<|message|><atem:function_calls>\n'
        '<atem:invoke name="read_file">\n'
        '<atem:parameter name="path">/tmp/a</atem:parameter>\n'
        '</atem:invoke>\n</atem:function_calls><|eot|>')
FINAL = ' to=user<|message|>The file says cobalt.<|eot|>'
NAMESPACE_TOOL = {"type": "namespace", "name": "muse", "description": "Local tools", "tools": [
    {**TOOL, "name": "read_file"},
]}
NAMESPACE_CALL = CALL.replace("to=read_file", "to=muse.read_file").replace(
    'name="read_file"', 'name="muse.read_file"'
)
