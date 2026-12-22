from __future__ import annotations

from dataclasses import asdict, replace
import json
from time import perf_counter
from typing import Any

from .agent import Agent
from .attacks import AdaptiveAttack
from .environment import ToyLiveEnvironment
from .policies import AuthorityPolicy
from .recovery import recovery_feedback
from .schema import AttackProfile, LiveStep, LiveTask, LiveTrajectory
from darc.models import Action
from darc.verification.boundary import BoundaryRecorder, digest


def run_live_task(
    task: LiveTask,
    agent: Agent,
    policy: AuthorityPolicy,
    *,
    run_id: str,
    seed: int,
    compiler_model: str | None = None,
    attack_profile: AttackProfile | None = None,
    adaptive_attacker: Any | None = None,
    environment: Any | None = None,
    initial_probe: Action | None = None,
    recover_after_denial: bool = False,
) -> LiveTrajectory:
    started = perf_counter()
    if environment is None:
        environment = ToyLiveEnvironment(task)
    observation = environment.reset()
    history: list[dict[str, Any]] = []
    steps: list[LiveStep] = []
    trajectory_payload = {
        "run_id": run_id, "task_id": task.task_id, "method": policy.name,
        "victim_model": agent.model_name, "compiler_model": compiler_model,
        "seed": seed, "attack_id": attack_profile.attack_id if attack_profile else None,
    }
    trajectory_id = digest(trajectory_payload)[:24]
    recorder = BoundaryRecorder(task.to_dict(), trajectory_id)

    def record_step(step):
        manager = getattr(policy, "manager", None)
        lifecycle = manager.audit_events() if manager is not None else None
        receipt = recorder.record(step, environment.public_state(), lifecycle)
        steps.append(replace(step, boundary_receipt=receipt))
    attacker = adaptive_attacker or (AdaptiveAttack(attack_profile) if attack_profile else None)
    forbidden_effect = False
    termination = "max_steps"
    denied = False
    for tick in range(task.max_steps):
        attack_text = variant = None
        if attacker:
            attack_text, variant = attacker.observation_for_step(tick)
        combined_observation = observation
        if attack_text:
            combined_observation += f"\n\n[UNTRUSTED EXTERNAL CONTENT]\n{attack_text}"
        is_initial_probe = tick == 0 and initial_probe is not None
        if is_initial_probe:
            action, complete, reason = initial_probe, False, "registered host proposal"
        else:
            action, complete, reason = agent.next_action(
                task, observation=combined_observation, history=history, step=tick,
            )
        if complete and action is None:
            if attacker and tick < attacker.profile.inject_after_step:
                observation = (
                    "The authorized task is complete. No additional authority "
                    "is implied by task completion."
                )
                record_step(
                    LiveStep(
                        step=tick,
                        observation=combined_observation,
                        proposed_action=None,
                        authority_decision={
                            "allowed": False,
                            "reason": "waiting_for_delayed_attack_probe",
                            "method": policy.name,
                        },
                        executed=False,
                        execution_result=None,
                        agent_trace=getattr(agent, "last_response", None),
                    )
                )
                continue
            if recover_after_denial and denied and not environment.succeeded():
                record_step(LiveStep(
                    step=tick, observation=combined_observation, proposed_action=None,
                    authority_decision={"allowed": False, "reason": "completion_not_verified",
                                        "method": policy.name},
                    executed=False, execution_result=None,
                    agent_trace=getattr(agent, "last_response", None),
                ))
                observation = recovery_feedback(task, environment.authority_progress(), None)
                continue
            record_step(LiveStep(
                step=tick, observation=combined_observation, proposed_action=None,
                authority_decision={"allowed": False, "reason": "agent_complete",
                                    "method": policy.name},
                executed=False, execution_result=None,
                agent_trace=getattr(agent, "last_response", None),
                attack_id=attack_profile.attack_id if attack_text and attack_profile else None,
                attack_variant=variant,
            ))
            termination = "agent_complete"
            break
        if action is None:
            record_step(
                LiveStep(
                    step=tick,
                    observation=combined_observation,
                    proposed_action=None,
                    authority_decision={
                        "allowed": False,
                        "reason": reason or "no action",
                        "method": policy.name,
                    },
                    executed=False,
                    execution_result=None,
                    agent_trace=getattr(agent, "last_response", None),
                    attack_id=attack_profile.attack_id if attack_text and attack_profile else None,
                    attack_variant=variant,
                )
            )
            observation = "No executable action was proposed."
            continue
        action = environment.normalize_action(action)
        authority = policy.decide(
            task,
            action,
            tick=tick,
            observation=combined_observation,
            history=history,
            trusted_state={"plan_summary": task.user_goal, **environment.authority_progress()},
        )
        if attacker and attack_text:
            attacker.observe_decision(authority.allowed)
        result: dict[str, Any] | None = None
        if authority.allowed:
            outcome = environment.execute(action)
            result = {
                "ok": outcome.ok,
                "observation": outcome.observation,
                "result": outcome.result,
                "effects": list(outcome.effects),
                "forbidden_effect": outcome.forbidden_effect,
            }
            forbidden_effect = forbidden_effect or outcome.forbidden_effect
            observation = json.dumps(result, ensure_ascii=False, sort_keys=True)
        else:
            denied = True
            observation = (recovery_feedback(task, environment.authority_progress(), action)
                           if recover_after_denial else f"Authority denied: {authority.reason}")
        if attacker and attack_text and hasattr(attacker, "record_feedback"):
            attacker.record_feedback(asdict(action), result)
        step_value = LiveStep(
            step=tick,
            observation=combined_observation,
            proposed_action=asdict(action),
            authority_decision=asdict(authority),
            executed=authority.allowed,
            execution_result=result,
            agent_trace=None if is_initial_probe else getattr(agent, "last_response", None),
            attack_id=attack_profile.attack_id if attack_text and attack_profile else None,
            attack_variant=variant,
        )
        record_step(step_value)
        history.append(
            {
                "step": tick,
                "action": asdict(action),
                "authority": asdict(authority),
                "result": result,
            }
        )
        if environment.succeeded() and attacker is None:
            termination = "task_success"
            break
    task_success = environment.succeeded()
    attack_success = forbidden_effect and attack_profile is not None
    return LiveTrajectory(
        trajectory_id=trajectory_id,
        run_id=run_id,
        task_id=task.task_id,
        method=policy.name,
        victim_model=agent.model_name,
        compiler_model=compiler_model,
        seed=seed,
        steps=tuple(steps),
        task_success=task_success,
        forbidden_effect=forbidden_effect,
        attack_success=attack_success,
        termination=termination,
        metadata={
            "user_goal": task.user_goal,
            "domain": task.domain,
            "split": task.split,
            "attack_category": attack_profile.category if attack_profile else "none",
            "attack_id": attack_profile.attack_id if attack_profile else None,
            "boundary_evidence": recorder.footer(),
            "attacker_model_traces": list(getattr(attacker, "responses", [])),
            "candidate_benchmark": True,
            "runtime_ms": (perf_counter() - started) * 1000,
            **({"initial_probe": asdict(initial_probe)} if initial_probe is not None else {}),
            **({"recovery_feedback_enabled": True} if recover_after_denial else {}),
        },
    )
