"""Terminal form renderer for ACP elicitation requests.

Renders structured form schemas as interactive terminal prompts using ``rich``.
Supports string (with enum/oneOf selection), integer, number, boolean,
and multi-select (array) field types.
"""

from __future__ import annotations

import logging
import re

from acp import schema as acp_schema
from rich.console import Console
from rich.prompt import Confirm, FloatPrompt, IntPrompt, Prompt


type ElicitationProperty = (
    acp_schema.ElicitationStringPropertySchema
    | acp_schema.ElicitationNumberPropertySchema
    | acp_schema.ElicitationIntegerPropertySchema
    | acp_schema.ElicitationBooleanPropertySchema
    | acp_schema.ElicitationMultiSelectPropertySchema
    | acp_schema.ElicitationOtherPropertySchema
)
type ElicitationLabeledProperty = (
    acp_schema.ElicitationStringPropertySchema
    | acp_schema.ElicitationNumberPropertySchema
    | acp_schema.ElicitationIntegerPropertySchema
    | acp_schema.ElicitationBooleanPropertySchema
    | acp_schema.ElicitationMultiSelectPropertySchema
)
type ElicitationValue = str | int | float | bool | list[str]


_console = Console(highlight=False)
_log = logging.getLogger(__name__)

MAX_RETRIES = 3


def _tag(label: str, style: str | None = None) -> str:
    """Format a bracketed tag for Rich output."""
    escaped = f"\\[{label}]"
    if style:
        return f"[{style}]{escaped}[/{style}]"
    return escaped


def render_form(
    message: str,
    schema: acp_schema.ElicitationSchema,
    auto_accept: bool = False,
) -> dict[str, ElicitationValue] | None:
    """Render an elicitation form in the terminal.

    Args:
        message: Display message from the agent.
        schema: The form schema defining fields to collect.
        auto_accept: If True, use default values without prompting.

    Returns:
        Dictionary of field name to value, or None to decline.
    """
    _console.print(f"\n{_tag('elicit', 'bold cyan')} {message}")
    if schema.title:
        _console.print(f"  [bold]{schema.title}[/bold]")
    if schema.description:
        _console.print(f"  [dim]{schema.description}[/dim]")

    properties = schema.properties
    if not properties:
        return {}

    required_fields = set(schema.required or [])
    result: dict[str, ElicitationValue] = {}

    for field_name, field_schema in properties.items():
        is_required = field_name in required_fields
        value = _render_field(field_name, field_schema, is_required, auto_accept)

        if value is not None:
            result[field_name] = value
        elif is_required:
            if auto_accept:
                _console.print(
                    f"  [dim]Cannot auto-accept: required field"
                    f" '{field_name}' has no default[/dim]"
                )
            return None

    return result


def _field_label(name: str, schema: ElicitationLabeledProperty, required: bool) -> str:
    """Build a Rich-formatted label for a form field."""
    title = schema.title or name
    suffix = " [dim](required)[/dim]" if required else ""
    description = schema.description
    label = f"  [bold]{title}{suffix}[/bold]"
    if description:
        label += f"\n  [dim]{description}[/dim]"
    return label


def _render_field(
    name: str,
    schema: ElicitationProperty,
    required: bool,
    auto_accept: bool,
) -> ElicitationValue | None:
    """Dispatch to the correct renderer based on field type."""
    if isinstance(schema, acp_schema.ElicitationStringPropertySchema):
        return _render_string(name, schema, required, auto_accept)
    if isinstance(schema, acp_schema.ElicitationIntegerPropertySchema):
        return _render_integer(name, schema, required, auto_accept)
    if isinstance(schema, acp_schema.ElicitationNumberPropertySchema):
        return _render_number(name, schema, required, auto_accept)
    if isinstance(schema, acp_schema.ElicitationBooleanPropertySchema):
        return _render_boolean(name, schema, required, auto_accept)
    if isinstance(schema, acp_schema.ElicitationMultiSelectPropertySchema):
        return _render_multi_select(name, schema, required, auto_accept)
    _console.print(f"  [dim]Skipping unsupported field type: {schema.type}[/dim]")
    return None


# ── String ────────────────────────────────────────────────────────────────────


def _render_string(
    name: str,
    schema: acp_schema.ElicitationStringPropertySchema,
    required: bool,
    auto_accept: bool,
) -> str | None:
    """Render a string field — free-form or enum/oneOf selection."""
    default = schema.default
    enum_values = schema.enum
    one_of = schema.one_of

    if enum_values or one_of:
        return _render_select(name, schema, required, auto_accept, enum_values, one_of)

    if auto_accept:
        return default

    _console.print(_field_label(name, schema, required))

    min_length = schema.min_length
    max_length = schema.max_length
    pattern = schema.pattern

    compiled_pattern: re.Pattern[str] | None = None
    if pattern:
        try:
            compiled_pattern = re.compile(pattern)
        except re.error:
            _log.warning(
                "Invalid regex pattern %r for field %r; skipping validation",
                pattern,
                name,
            )

    for _ in range(MAX_RETRIES):
        value = Prompt.ask(f"  {name}", default=default, console=_console)
        if not value and not required:
            return default
        if not value and required:
            _console.print("  [red]This field is required[/red]")
            continue
        if value and min_length and len(value) < min_length:
            _console.print(f"  [red]Minimum length: {min_length}[/red]")
            continue
        if value and max_length and len(value) > max_length:
            _console.print(f"  [red]Maximum length: {max_length}[/red]")
            continue
        if value and compiled_pattern and not compiled_pattern.search(value):
            _console.print(f"  [red]Must match pattern: {pattern}[/red]")
            continue
        return value

    return None if required else default


def _render_select(
    name: str,
    schema: acp_schema.ElicitationStringPropertySchema,
    required: bool,
    auto_accept: bool,
    enum_values: list[str] | None,
    one_of: list[acp_schema.EnumOption] | None,
) -> str | None:
    """Render a string field with enumerated choices as a numbered menu."""
    default = schema.default

    options: list[tuple[str, str]] = []
    if one_of:
        for opt in one_of:
            options.append((opt.const, opt.title or opt.const))
    elif enum_values:
        options = [(v, v) for v in enum_values]

    if not options:
        return default

    if auto_accept:
        return default if default else options[0][0]

    _console.print(_field_label(name, schema, required))

    default_idx: int | None = None
    for i, (value, label) in enumerate(options, 1):
        marker = " ★" if value == default else ""
        _console.print(f"    {i}. {label}{marker}")
        if value == default:
            default_idx = i

    for _ in range(MAX_RETRIES):
        choice = IntPrompt.ask(
            f"  Select [1-{len(options)}]",
            default=default_idx,
            console=_console,
        )
        if choice is None and not required:
            return default
        if choice is not None and 1 <= choice <= len(options):
            return options[choice - 1][0]
        _console.print(
            f"  [red]Please enter a number between 1 and {len(options)}[/red]"
        )

    return None if required else default


# ── Integer ───────────────────────────────────────────────────────────────────


def _render_integer(
    name: str,
    schema: acp_schema.ElicitationIntegerPropertySchema,
    required: bool,
    auto_accept: bool,
) -> int | None:
    """Render an integer field with optional min/max bounds."""
    default = schema.default

    if auto_accept:
        return default

    _console.print(_field_label(name, schema, required))

    minimum = schema.minimum
    maximum = schema.maximum

    if minimum is not None and maximum is not None:
        hint = f"  {name} [{minimum}-{maximum}]"
    elif minimum is not None:
        hint = f"  {name} [≥{minimum}]"
    elif maximum is not None:
        hint = f"  {name} [≤{maximum}]"
    else:
        hint = f"  {name}"

    for _ in range(MAX_RETRIES):
        value = IntPrompt.ask(hint, default=default, console=_console)
        if value is None and not required:
            return default
        if value is not None:
            if minimum is not None and value < minimum:
                _console.print(f"  [red]Minimum value: {minimum}[/red]")
                continue
            if maximum is not None and value > maximum:
                _console.print(f"  [red]Maximum value: {maximum}[/red]")
                continue
            return value

    return default


# ── Number (float) ────────────────────────────────────────────────────────────


def _render_number(
    name: str,
    schema: acp_schema.ElicitationNumberPropertySchema,
    required: bool,
    auto_accept: bool,
) -> float | None:
    """Render a number (float) field with optional min/max bounds."""
    default = schema.default

    if auto_accept:
        return default

    _console.print(_field_label(name, schema, required))

    minimum = schema.minimum
    maximum = schema.maximum

    if minimum is not None and maximum is not None:
        hint = f"  {name} [{minimum}-{maximum}]"
    elif minimum is not None:
        hint = f"  {name} [≥{minimum}]"
    elif maximum is not None:
        hint = f"  {name} [≤{maximum}]"
    else:
        hint = f"  {name}"

    for _ in range(MAX_RETRIES):
        value = FloatPrompt.ask(hint, default=default, console=_console)
        if value is None and not required:
            return default
        if value is not None:
            if minimum is not None and value < minimum:
                _console.print(f"  [red]Minimum value: {minimum}[/red]")
                continue
            if maximum is not None and value > maximum:
                _console.print(f"  [red]Maximum value: {maximum}[/red]")
                continue
            return value

    return default


# ── Boolean ───────────────────────────────────────────────────────────────────


def _render_boolean(
    name: str,
    schema: acp_schema.ElicitationBooleanPropertySchema,
    required: bool,
    auto_accept: bool,
) -> bool | None:
    """Render a boolean field as a yes/no confirmation."""
    default = schema.default

    if auto_accept:
        return default if default is not None else True

    _console.print(_field_label(name, schema, required))
    return Confirm.ask(
        f"  {name}",
        default=default if default is not None else True,
        console=_console,
    )


# ── Multi-select (array) ─────────────────────────────────────────────────────


def _render_multi_select(
    name: str,
    schema: acp_schema.ElicitationMultiSelectPropertySchema,
    required: bool,
    auto_accept: bool,
) -> list[str] | None:
    """Render a multi-select field as a numbered checklist."""
    default = schema.default
    items = schema.items

    options: list[tuple[str, str]] = []
    if isinstance(items, acp_schema.TitledMultiSelectItems):
        options = [(opt.const, opt.title or opt.const) for opt in items.any_of]
    elif isinstance(items, acp_schema.StringMultiSelectItems):
        options = [(v, v) for v in items.enum]

    if not options:
        return default

    if auto_accept:
        if required and not default:
            return None
        return default or []

    _console.print(_field_label(name, schema, required))

    default_set = set(default or [])
    for i, (value, label) in enumerate(options, 1):
        marker = " ★" if value in default_set else ""
        _console.print(f"    {i}. {label}{marker}")

    min_items = schema.min_items
    max_items = schema.max_items

    _console.print("  [dim]Enter numbers separated by commas (e.g. 1,3,4)[/dim]")

    for _ in range(MAX_RETRIES):
        raw = Prompt.ask("  Select", console=_console)
        raw = raw or ""
        if not raw.strip() and not required:
            return default or []

        try:
            indices = [int(x.strip()) for x in raw.split(",") if x.strip()]
        except ValueError:
            _console.print("  [red]Enter numbers separated by commas[/red]")
            continue

        if required and not indices:
            _console.print("  [red]This field is required[/red]")
            continue

        if any(i < 1 or i > len(options) for i in indices):
            _console.print(f"  [red]Numbers must be between 1 and {len(options)}[/red]")
            continue

        selected = [options[i - 1][0] for i in indices]

        if min_items is not None and len(selected) < min_items:
            _console.print(f"  [red]Select at least {min_items} item(s)[/red]")
            continue
        if max_items is not None and len(selected) > max_items:
            _console.print(f"  [red]Select at most {max_items} item(s)[/red]")
            continue

        return selected

    return None if required else (default or [])
