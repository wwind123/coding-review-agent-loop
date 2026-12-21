"""Registry for supported agent backends."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from .base import AgentBackend, AgentName, AgentResult, response_turn_scope, close_image_inputs
from .antigravity import BACKEND as ANTIGRAVITY_BACKEND
from .claude import BACKEND as CLAUDE_BACKEND
from .codex import BACKEND as CODEX_BACKEND
from .gemini import BACKEND as GEMINI_BACKEND
from ..errors import AgentLoopError
from ..runner import Runner
from ..logging import log

if TYPE_CHECKING:
    from ..config import AgentLoopConfig

BACKENDS: dict[AgentName, AgentBackend] = {
    "claude": CLAUDE_BACKEND,
    "codex": CODEX_BACKEND,
    "gemini": GEMINI_BACKEND,
    "antigravity": ANTIGRAVITY_BACKEND,
}


def get_backend(agent: AgentName) -> AgentBackend:
    from ..reviewer_seats import seat_backend
    try:
        return BACKENDS[seat_backend(agent)]
    except KeyError as exc:
        raise AgentLoopError(f"Unsupported agent: {agent}") from exc


def agent_display_name(agent: AgentName) -> str:
    from ..reviewer_seats import SeatAgent
    if isinstance(agent, SeatAgent):
        return str(agent)
    return get_backend(agent).display_name


def _configured_model_label(
    agent: AgentName, config: AgentLoopConfig | None, *, role: str | None = None
) -> str | None:
    """The model label declared in config for `agent`, or None if not declared.

    Codex and Claude append the resolver's selected effort; antigravity's model
    string already embeds effort (e.g. "Gemini 3.1 Pro (High)"), so it is used
    verbatim.
    """
    if config is None:
        return None
    if agent == "antigravity":
        return config.antigravity_models[0] if config.antigravity_models else None
    if agent == "codex":
        from ..config import resolve_invocation

        invocation = resolve_invocation(config, provider="codex", role=role)
        if not invocation.configured_model:
            if invocation.effort_source == "tool_default":
                return None
            model = "unknown model"
        else:
            model = invocation.configured_model
        return f"{model} ({invocation.resolved_effort})"
    if agent == "gemini":
        return config.gemini_model or None
    if agent == "claude":
        from ..config import resolve_invocation

        invocation = resolve_invocation(config, provider="claude", role=role)
        if not invocation.configured_model:
            if invocation.effort_source == "tool_default":
                return None
            model = "unknown model"
        else:
            model = invocation.configured_model
        return f"{model} ({invocation.resolved_effort})"
    return None


def agent_signature(
    agent: AgentName,
    config: AgentLoopConfig | None = None,
    model_used: str | None = None,
    *,
    role: str | None = None,
) -> str:
    """Build the `-- {signature}` label for `agent`.

    Precedence: the model that actually ran (`model_used`, ground truth) > the
    model declared in config > the generic provider signature. When no model is
    known, returns the generic signature unchanged so existing output is stable.
    """
    from ..reviewer_seats import SeatAgent
    if isinstance(agent, SeatAgent):
        label = model_used or agent.model_chain[0]
        if agent.backend in {"codex", "claude"} and model_used is None:
            from ..config import DEFAULT_REASONING_EFFORT
            label = f"{label} ({agent.effort or DEFAULT_REASONING_EFFORT})"
        return f"{agent} ({agent_signature(agent.backend, model_used=label)})"
    base = get_backend(agent).signature
    label = model_used or _configured_model_label(agent, config, role=role)
    if not label:
        return base
    return f"{base}: {label}"


def default_agent_args(
    agent: AgentName, *, dangerous: bool, mode: str | None = None
) -> tuple[str, ...]:
    # Sandboxed grants are built per invocation from the role, never statically.
    if mode == "sandboxed":
        return ()
    return get_backend(agent).default_args(dangerous=dangerous or mode == "dangerous")


@close_image_inputs
def run_agent_result(
    runner: Runner,
    *,
    agent: AgentName,
    config: AgentLoopConfig,
    prompt: str,
    session_id: str | None = None,
    run_id: str | None = None,
    role: str | None = None,
    label: str | None = None,
    timeout_seconds: float | None = None,
    attempt_suffix: str | None = None,
    image_inputs=None,
) -> AgentResult:
    from ..agent_permissions import SANDBOXED_PROVIDERS, is_sandboxed
    from ..reviewer_seats import SeatAgent, seat_backend

    if image_inputs is not None:
        from ..review_images_capabilities import require_image_invocation
        config = require_image_invocation(image_inputs, config, agent,
                                          role=role, session_id=session_id)

    backend_agent = seat_backend(agent)
    if isinstance(agent, SeatAgent):
        # Backend adapters read provider-specific fields. Give each seat an
        # immutable invocation view so fallback and workdir never bleed across
        # two seats of the same provider.
        overrides: dict[str, object] = {
            f"{backend_agent}_dir": agent.workdir,
            "active_reviewer_seat_id": str(agent),
        }
        if backend_agent == "antigravity":
            if config.active_reviewer_seat_id == agent:
                # A validated seat turn already narrowed the chain and
                # forwarded its resolved --model argument (#2251): keep both.
                overrides.update(antigravity_models=config.antigravity_models, antigravity_model=None)
            else:
                overrides.update(
                    antigravity_models=agent.model_chain,
                    antigravity_model=None,
                    antigravity_model_argument=None,
                )
        elif backend_agent == "codex":
            from ..config import DEFAULT_REASONING_EFFORT
            overrides.update(
                reviewer_codex_model=agent.model_chain[0],
                reviewer_codex_reasoning_effort=agent.effort or DEFAULT_REASONING_EFFORT,
            )
        elif backend_agent == "claude":
            from ..config import DEFAULT_REASONING_EFFORT
            overrides.update(
                reviewer_claude_model=agent.model_chain[0],
                reviewer_claude_effort=agent.effort or DEFAULT_REASONING_EFFORT,
            )
        else:
            overrides.update(gemini_model=agent.model_chain[0])
        config = replace(config, **overrides)
    elif config.active_reviewer_seat_id is not None:
        # A format-repair or recovery provider may be invoked while validating
        # a seat response; it must keep its own artifact and log namespace.
        config = replace(config, active_reviewer_seat_id=None)

    if is_sandboxed(config) and backend_agent not in SANDBOXED_PROVIDERS:
        # Runtime backstop for config validation: an unsupported backend has
        # no role grant, so it must never be spawned in sandboxed mode.
        raise AgentLoopError(
            f"--agent-permissions sandboxed refuses to run {agent!r}: only Claude and "
            "Codex have role-scoped grants."
        )
    # Configure the runner at the backend boundary so direct library callers
    # and the CLI use the same immutable containment
    # policy.  Test doubles inherit this method but their scripted spawn path
    # remains authoritative and does not need a systemd probe.
    configure = getattr(runner, "configure_from_config", None)
    if callable(configure):
        configure(config)
    set_role = getattr(runner, "set_containment_role", None)
    if callable(set_role):
        set_role(role)
    from ..config import resolve_invocation

    invocation = resolve_invocation(config, provider=backend_agent, role=role)
    log(
        config,
        f"Resolved {agent} {role or 'turn'}: model={invocation.configured_model or 'unknown'} "
        f"effort={invocation.resolved_effort or 'unspecified'} "
        f"source={invocation.effort_source or 'provider-default'}",
    )
    kwargs: dict[str, object] = dict(
        session_id=session_id,
        run_id=run_id,
        role=role,
        label=label,
        timeout_seconds=timeout_seconds,
    )
    if attempt_suffix is not None:
        kwargs["attempt_suffix"] = attempt_suffix
    if image_inputs is not None:
        kwargs["image_inputs"] = image_inputs
    from .. import checkout_verification

    # Verify the assigned checkout before the backend can spawn, on every
    # attempt (retries, replays and fallbacks all re-enter here).  Tool-isolated
    # roles run in a temporary non-checkout directory; dry-run touches nothing.
    checked = not getattr(runner, "dry_run", False) and role not in (
        checkout_verification.TOOL_ISOLATED_ROLES
    )
    checkout = get_backend(backend_agent).workdir(config)
    if checked:
        checkout_verification.verify_checkout(
            config, runner, path=checkout, agent=agent, purpose=f"{role or 'agent'} turn"
        )
        from ..worktree_pr_env import refuse_linked_turn

        # #1652: no turn that can write may start while links into the shared
        # clone remain, judged from the registration and the live turn role.
        refuse_linked_turn(config, checkout, role=role, agent=agent)
    try:
        # A direct invocation outside a validated turn (for example the
        # post-authentication evidence correction or semantic dedupe) removes
        # its per-turn response directory here, once the backend has captured
        # the response text; inside a validated turn, that turn's scope does
        # it after diagnostics (#1560).
        with response_turn_scope(
            on_error=lambda message: log(config, message), reuse_enclosing=True
        ):
            result = get_backend(backend_agent).run(
                runner,
                config,
                prompt,
                **kwargs,
            )
    finally:
        if checked:
            checkout_verification.record_checkout_baseline(
                config, runner, checkout, source=f"{agent} {role or 'agent'} turn"
            )
    # Capture the coder's broker turn immediately. A later semantic repair
    # runs with containment role ``repair`` and creates a fresh broker turn;
    # that repair turn must not replace the handles issued by this response.
    acquisition_turn_id = None
    acquisition_observations: tuple[object, ...] = ()
    if role == "coder":
        acquisition_turn_id = getattr(runner, "latest_test_turn_id", None)
        current_observations = getattr(runner, "current_test_turn_observations", None)
        if callable(current_observations):
            acquisition_observations = tuple(current_observations())
    result = replace(
        result,
        test_turn_id=(
            acquisition_turn_id
            if isinstance(acquisition_turn_id, str) and acquisition_turn_id
            else None
        ),
        test_turn_observations=acquisition_observations,
    )
    # Resolve identity at the common backend boundary so direct library calls,
    # retries, and session resumes carry the same metadata as CLI turns.
    if (
        invocation.resolved_effort is not None
        and result.observed_effort is not None
        and result.observed_effort != invocation.resolved_effort
    ):
        log(
            config,
            f"Warning: {agent} observed effort {result.observed_effort!r} differs from "
            f"configured {invocation.resolved_effort!r}; retaining the completed turn.",
        )
    if (
        invocation.configured_model
        and result.observed_model
        and invocation.configured_model != result.observed_model
    ):
        log(
            config,
            f"Warning: {agent} observed model {result.observed_model!r} differs from "
            f"configured {invocation.configured_model!r}; retaining the completed turn.",
        )
    observed_model = result.observed_model
    if backend_agent == "antigravity" and observed_model is None and result.model_used:
        observed_model = result.model_used
    selected_model = observed_model or invocation.configured_model
    selected_effort = result.observed_effort or invocation.resolved_effort
    model_used = result.model_used
    if backend_agent in {"codex", "claude"} and selected_effort is not None:
        model_used = f"{selected_model or 'unknown model'} ({selected_effort})"
    elif observed_model:
        model_used = observed_model
    return replace(
        result,
        provider=backend_agent,
        role=role,
        configured_model=invocation.configured_model,
        configured_effort=invocation.resolved_effort,
        effort_source=invocation.effort_source,
        observed_model=observed_model,
        model_used=model_used,
    )
