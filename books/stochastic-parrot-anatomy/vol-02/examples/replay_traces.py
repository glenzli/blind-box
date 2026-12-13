#!/usr/bin/env python3
"""复算《随机鹦鹉解剖学》卷二第七章的三条合成轨迹。"""

import json
from datetime import datetime, time, timedelta, timezone
from hashlib import sha256
from math import isclose, sqrt


def check(condition, message):
    if not condition:
        raise SystemExit(f"复算未通过。{message}")


def replay_text():
    """用预置 logits 重放文本轨迹，只记录逻辑缓存长度。"""
    prompt_ids = [1, 2, 7, 3, 4, 8, 9, 10, 11, 12, 5, 6]
    token_ids = range(20)
    blocked_ids = (0, 1, 2, 3, 4, 5, 6, 19)
    eos_id = 18
    minimum_output_tokens = 1
    pieces = {14: "空气分子", 15: "使蓝光", 16: "比红光更易散射", 17: "。"}
    listed_logits = [
        {14: 4.20, 15: 3.80, 17: 1.10},
        {15: 5.00},
        {16: 4.70},
        {17: 5.30},
        {18: 6.00},
    ]

    selected_ids = []
    deltas = []
    cache_lengths = [len(prompt_ids)]
    for scores_at_step in listed_logits:
        logits = [scores_at_step.get(token_id, -1.0) for token_id in token_ids]
        for token_id in blocked_ids:
            logits[token_id] = float("-inf")
        if len(selected_ids) < minimum_output_tokens:
            logits[eos_id] = float("-inf")

        # 同分时取编号较小的词元。其余处理器在此夹具里不改变分数。
        token_id = max(token_ids, key=logits.__getitem__)
        selected_ids.append(token_id)
        if token_id == eos_id:
            break

        check(token_id in pieces, f"文本轨迹选中了没有文本片段的词元 {token_id}")
        deltas.append({"sequence_no": len(deltas), "text": pieces[token_id]})
        cache_lengths.append(cache_lengths[-1] + 1)

    text = "".join(delta["text"] for delta in deltas)
    check(selected_ids == [14, 15, 16, 17, 18], "文本轨迹的选择序列不匹配")
    check([delta["sequence_no"] for delta in deltas] == [0, 1, 2, 3], "文本 delta 数量或序号不匹配")
    check(text == "空气分子使蓝光比红光更易散射。", "文本轨迹的最终输出不匹配")
    check(cache_lengths == [12, 13, 14, 15, 16], "缓存长度不匹配，EOS 不应写入缓存")
    return {
        "text": text,
        "prompt_ids": prompt_ids,
        "listed_logits": listed_logits,
        "selected_ids": selected_ids,
        "stream_deltas": deltas,
        "cache_lengths": cache_lengths,
        "cache_final_length": cache_lengths[-1],
        "finish_reason": "eos",
    }


def replay_diffusion():
    """实际计算二维 DDIM 更新，并另列书中约定的四次合批形状。"""

    alpha_bar = [1.0, 0.64, 0.25]
    z_2 = [1.0, -1.0]
    epsilon_2 = [0.2, -0.1]
    epsilon_1 = [0.1, -0.2]
    sigma = 0
    check(sigma == 0, "二维去噪算例采用确定性 DDIM，要求 sigma 为零")

    def step(latent, epsilon, alpha_current, alpha_next):
        signal_current = sqrt(alpha_current)
        noise_current = sqrt(1.0 - alpha_current)
        clean = [
            (value - noise_current * noise) / signal_current
            for value, noise in zip(latent, epsilon)
        ]
        signal_next = sqrt(alpha_next)
        noise_next = sqrt(1.0 - alpha_next)
        updated = [
            signal_next * value + noise_next * noise
            for value, noise in zip(clean, epsilon)
        ]
        return clean, updated

    z0_hat_from_2, z1 = step(z_2, epsilon_2, alpha_bar[2], alpha_bar[1])
    z0_hat_from_1, z0 = step(z1, epsilon_1, alpha_bar[1], alpha_bar[0])
    absolute_tolerance = 1e-6
    comparisons = (
        ("z0_hat_from_2", z0_hat_from_2, (1.653590, -1.826795)),
        ("z1", z1, (1.442872, -1.521436)),
        ("z0_hat_from_1", z0_hat_from_1, (1.728590, -1.751795)),
    )
    for name, actual, expected in comparisons:
        check(
            len(actual) == len(expected)
            and all(
                isclose(value, reference, abs_tol=absolute_tolerance, rel_tol=0.0)
                for value, reference in zip(actual, expected)
            ),
            f"二维 DDIM 的 {name} 不匹配：{actual}",
        )
    check(z0 == z0_hat_from_1, "终点 alpha_bar 为 1 时应返回最后一次干净估计")

    schedule = [999, 749, 499, 249, 0]
    denoiser_times = schedule[:-1]
    check(len(denoiser_times) == 4 and schedule[-1] == 0, "图像轨迹的形状日程不匹配")
    return {
        "fixture": {
            "alpha_bar": alpha_bar,
            "z_2": z_2,
            "epsilon_2": epsilon_2,
            "epsilon_1": epsilon_1,
            "sigma": sigma,
        },
        "z0_hat_from_2": z0_hat_from_2,
        "z1": z1,
        "z0_hat_from_1": z0_hat_from_1,
        "absolute_tolerance": absolute_tolerance,
        "declared_shape_ledger": {
            "batched_denoising_steps": len(denoiser_times),
            "denoiser_times": denoiser_times,
            "branches_per_step": 2,
            "condition_order": ["negative", "positive"],
            "epsilon_batch_shape": [2, 4, 64, 64],
            "final_latent_shape": [1, 4, 64, 64],
            "image_shape": [1, 3, 512, 512],
        },
    }


def replay_calendar():
    """用书中固定的 +08:00 时差复算日历轨迹。"""
    local_offset = timezone(timedelta(hours=8))
    reference_clock = datetime.fromisoformat("2026-07-19T14:00:00+08:00")
    tomorrow = reference_clock.astimezone(local_offset).date() + timedelta(days=1)
    proposal = {
        "calendar_id": "primary",
        "title": "带护照",
        "local_date": "2026-07-20",
        "local_time": "09:00",
        "duration_minutes": 10,
    }
    check(proposal["local_date"] == tomorrow.isoformat(), "calendar: tomorrow")
    start = datetime.combine(
        tomorrow, time.fromisoformat(proposal["local_time"]), tzinfo=local_offset
    )
    end = start + timedelta(minutes=proposal["duration_minutes"])
    check(start.isoformat() == "2026-07-20T09:00:00+08:00", "calendar: start")
    check(end.isoformat() == "2026-07-20T09:10:00+08:00", "calendar: end")

    tenant, subject = "workspace-42", "user-42"
    tool = "calendar.create_event@v1"
    calendars = {("workspace-42", "user-42", "primary"): "cal_42_primary"}
    calendar_id = calendars[(tenant, subject, proposal["calendar_id"])]
    arguments = {
        "calendar_id": calendar_id,
        "title": proposal["title"],
        "start": start.isoformat(),
        "duration_minutes": proposal["duration_minutes"],
    }
    expires_at = datetime.fromisoformat("2026-07-19T14:05:00+08:00")
    call = {
        "tenant": tenant,
        "subject": subject,
        "tool": tool,
        "normalized_arguments": arguments,
        "expires_at": expires_at.isoformat(),
    }

    def hash_fields(*fields):
        encoded = json.dumps(
            fields, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return sha256(encoded).hexdigest()

    def confirmation_digest(candidate):
        return hash_fields(
            candidate["tenant"],
            candidate["subject"],
            candidate["tool"],
            candidate["normalized_arguments"],
            candidate["expires_at"],
        )

    recorded_digest = "97b96baccb335fb75de816d78b6f99ea00377acc0f0426e3e48e6fa2872363a5"
    invocation_digest = confirmation_digest(call)
    check(invocation_digest == recorded_digest, "calendar: confirmation digest")

    capabilities = {"calendar.read", "calendar.write:cal_42_primary"}
    authorized = f"calendar.write:{calendar_id}" in capabilities

    def confirmation_usable(candidate, now, currently_authorized):
        return (
            currently_authorized
            and now < expires_at
            and confirmation_digest(candidate) == recorded_digest
        )

    accepted = confirmation_usable(call, reference_clock, authorized)
    check(accepted, "calendar: unchanged authorized call is approved")

    changes = {
        "start": {
            "normalized_arguments": {
                **arguments,
                "start": (start + timedelta(hours=1)).isoformat(),
            }
        },
        "duration": {
            "normalized_arguments": {
                **arguments,
                "duration_minutes": arguments["duration_minutes"] + 5,
            }
        },
        "calendar": {
            "normalized_arguments": {**arguments, "calendar_id": "cal_alternate"}
        },
        "tenant": {"tenant": "workspace-alternate"},
        "subject": {"subject": "user-alternate"},
        "tool_version": {"tool": "calendar.create_event@v2"},
        "expiry": {"expires_at": (expires_at + timedelta(minutes=1)).isoformat()},
    }
    for label, replacement in changes.items():
        changed = {**call, **replacement}
        check(
            not confirmation_usable(changed, reference_clock, authorized),
            f"calendar: changed {label} must invalidate approval",
        )
    check(
        not confirmation_usable(call, expires_at, authorized),
        "calendar: approval expires at its deadline",
    )
    check(
        not confirmation_usable(call, reference_clock, False),
        "calendar: approval does not replace current authorization",
    )

    idempotency_key = "req-42:create-event:1"
    request_digest = hash_fields(tenant, tool, arguments)

    def state_after_timeout(status_receipt):
        # 夹具提供的是原操作的可信查账回执。
        if status_receipt is None or status_receipt.get("key") != idempotency_key:
            return "OUTCOME_UNKNOWN"
        if status_receipt.get("status") == "committed" and status_receipt.get("event_id"):
            return "COMMITTED"
        if status_receipt.get("status") == "confirmed_uncommitted":
            return "FAILED_BEFORE_COMMIT"
        return "OUTCOME_UNKNOWN"

    timeout_state = state_after_timeout(None)
    uncommitted_state = state_after_timeout(
        {"key": idempotency_key, "status": "confirmed_uncommitted"}
    )
    commit_receipt = {
        "key": idempotency_key,
        "status": "committed",
        "event_id": "evt_6K2",
    }
    recovered_state = state_after_timeout(commit_receipt)
    check(timeout_state == "OUTCOME_UNKNOWN", "calendar: timeout lacks commit evidence")
    check(
        state_after_timeout({"key": idempotency_key, "status": "not_found"})
        == "OUTCOME_UNKNOWN",
        "calendar: missing lookup result does not prove no commitment",
    )
    check(uncommitted_state == "FAILED_BEFORE_COMMIT", "calendar: proven uncommitted")
    check(recovered_state == "COMMITTED", "calendar: recovered commit")

    return {
        "reference_clock": reference_clock.isoformat(),
        "resolved_local_date": tomorrow.isoformat(),
        "normalized_arguments": arguments,
        "end": end.isoformat(),
        "confirmation": {
            "confirmation_id": "confirm_01",
            "expires_at": expires_at.isoformat(),
            "invocation_digest": invocation_digest,
            "accepted": accepted,
            "changes_rejected": list(changes),
        },
        "idempotency_key": idempotency_key,
        "request_digest": request_digest,
        "timeout_reconciliation": {
            "on_timeout": timeout_state,
            "if_confirmed_uncommitted": uncommitted_state,
            "if_commit_recovered": recovered_state,
            "event_id": commit_receipt["event_id"],
            "write_attempts_in_recovered_case": 1,
            "status_reads_in_recovered_case": 1,
        },
    }


def main():
    results = {
        "text": replay_text(),
        "diffusion": replay_diffusion(),
        "calendar": replay_calendar(),
    }
    print(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
