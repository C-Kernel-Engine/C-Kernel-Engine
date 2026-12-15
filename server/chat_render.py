"""Sandboxed publisher template rendering shared by terminal and HTTP sessions."""
import hashlib
import json
from datetime import datetime

try:
    import jinja2
    import jinja2.ext
    import jinja2.nodes
    import jinja2.sandbox

    _JINJA_AVAILABLE = True
except ImportError:
    jinja2 = None
    _JINJA_AVAILABLE = False


class TemplateRenderError(RuntimeError):
    """The selected template failed; callers must not substitute another format."""


if _JINJA_AVAILABLE:
    class _TemplateGeneration(jinja2.ext.Extension):
        """Render publisher generation blocks without recording assistant masks."""

        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return jinja2.nodes.CallBlock(self.call_method("_render_body"), [], [], body).set_lineno(lineno)

        def _render_body(self, caller):
            return caller()


def render_selected_template(
    tmpl_str, messages, *, tools=None, tool_choice=None, namespace_descriptions=None,
    effective_thinking="suppressed", add_generation_prompt=True,
    renderer_tokens=None, render_time=None,
):
    digest = hashlib.sha256(tmpl_str.encode("utf-8")).hexdigest()
    if not _JINJA_AVAILABLE:
        raise TemplateRenderError(
            f"selected chat template sha256:{digest} cannot render: Jinja2 is unavailable"
        )
    try:
        # OpenAI chat messages omit tool_calls on ordinary assistant turns.
        # Publisher templates may access message.tool_calls directly, as the
        # Transformers renderer permits for this optional field.
        messages = [
            {"tool_calls": [], **message}
            if message.get("role") == "assistant" else message
            for message in messages
        ]
        def _raise_exception(message: str = "") -> None:
            raise ValueError(str(message))

        env = jinja2.sandbox.SandboxedEnvironment(
            undefined=jinja2.StrictUndefined, autoescape=False,
            extensions=["jinja2.ext.loopcontrols", _TemplateGeneration],
            # Match the reference chat-template rendering semantics
            # (transformers' apply_chat_template): block tags consume their
            # surrounding whitespace, so e.g. a comment line before
            # {{ bos_token }} cannot leak a stray newline into the prompt.
            trim_blocks=True, lstrip_blocks=True,
        )
        # Transformers' chat renderer uses JSON text here. Jinja's built-in
        # tojson HTML-escapes quotes even with autoescape disabled, changing
        # publisher tool schemas and their token IDs.
        env.filters["tojson"] = lambda value, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
            value, ensure_ascii=ensure_ascii, indent=indent,
            separators=separators, sort_keys=sort_keys,
        )
        captured_time = render_time if render_time is not None else datetime.now()
        env.globals["strftime_now"] = lambda format: captured_time.strftime(format)
        tmpl = env.from_string(tmpl_str)
        return str(
            tmpl.render(
                messages=messages,
                tools=tools,
                documents=None,
                enable_citations=False,
                continue_final_message=False,
                tool_choice=tool_choice,
                enable_thinking=(effective_thinking == "visible"),
                add_generation_prompt=add_generation_prompt,
                add_vision_id=False,
                raise_exception=_raise_exception,
                tool_namespace_descriptions=namespace_descriptions or {},
                **(renderer_tokens or {}),
            )
        )
    except Exception as exc:
        raise TemplateRenderError(
            f"selected chat template sha256:{digest} cannot render: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
