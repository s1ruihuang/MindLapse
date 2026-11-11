"""
04_generate_posts.py

Narrates each (persona, timeline-step) pair into social-media-style posts
using Claude, conditioned on: persona background + current life event +
the simulated latent psychological state.

Requires your OWN Anthropic API key (never hardcode it):
    export ANTHROPIC_API_KEY="sk-ant-..."
    pip install anthropic pandas
    python 04_generate_posts.py --n-personas 150

This script does NOT run inside the sandbox that built the earlier steps
(no key is configured there) -- run it in your own environment.

Design notes for the paper's Methodology section:
  - One API call per (persona, step) rather than per-persona-whole-timeline,
    so each post batch is conditioned on the *current* latent_state value
    rather than the model having to infer/carry state across a long context.
  - Temperature and a short "avoid clinical language" instruction are used
    to keep output looking like genuine social posts rather than case notes.
  - A parallel "flattened control" run (see --control flag) generates posts
    for the same personas with latent_state pinned near 0 throughout, to
    give you a matched negative/control cohort for the same population.
"""

import argparse
import json
import os
import time

import pandas as pd

PROC_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

SYSTEM_PROMPT = """You are simulating realistic, first-person social media posts \
(Singapore-English register, casual, occasionally Singlish) for a synthetic \
research persona. You are NOT diagnosing, endorsing, or instructing self-harm. \
Depict emotional states plausibly and restrainedly -- avoid graphic self-harm \
content, avoid explicit method/means details, and avoid melodrama. Output \
ONLY valid JSON, no preamble, no markdown fences."""

USER_PROMPT_TEMPLATE = """Persona background:
{persona_summary}

Timeline so far (most recent step last):
{timeline_context}

Current step:
  Event: {event_label}
  Simulated latent psychological state (range -10 very distressed to +10 very \
positive/stable, 0 = neutral baseline): {latent_state}

Write {n_posts} short social-media-style posts (1-3 sentences each) that this \
persona might plausibly post around this event, consistent with their \
background and the latent_state value. Do not mention the numeric state or \
the word "latent state" in the posts themselves -- express it only through \
tone, word choice, and content.

Return JSON: {{"posts": ["...", "..."]}}"""


def build_timeline_context(steps_so_far):
    if not steps_so_far:
        return "(none yet -- this is the first entry)"
    lines = []
    for s in steps_so_far:
        lines.append(f"  t={s['t']}: {s['event_label']} (state={s['latent_state']})")
    return "\n".join(lines)


def call_claude(client, persona_summary, steps_so_far, current_step, n_posts=3):
    user_prompt = USER_PROMPT_TEMPLATE.format(
        persona_summary=persona_summary,
        timeline_context=build_timeline_context(steps_so_far),
        event_label=current_step["event_label"],
        latent_state=current_step["latent_state"],
        n_posts=n_posts,
    )

    resp = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )

    text = resp.content[0].text.strip()
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        parsed = json.loads(text)
        return parsed.get("posts", [])
    except json.JSONDecodeError:
        print(f"  [warn] could not parse model output, skipping. Raw: {text[:200]}")
        return []


def persona_summary_from_row(persona_row) -> str:
    return (
        f"{persona_row.get('age')} year old {persona_row.get('sex', '')}, "
        f"{persona_row.get('marital_status', '')}, {persona_row.get('occupation', '')}, "
        f"lives in {persona_row.get('planning_area', '')}. "
        f"{persona_row.get('persona', '')} "
        f"Career goals: {persona_row.get('career_goals_and_ambitions', '')}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-posts-per-step", type=int, default=3)
    parser.add_argument("--sleep", type=float, default=0.5, help="seconds between API calls (rate limiting)")
    parser.add_argument("--limit", type=int, default=None, help="cap number of personas processed (for testing)")
    args = parser.parse_args()

    try:
        import anthropic
    except ImportError:
        raise SystemExit("Run: pip install anthropic")

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise SystemExit("Set ANTHROPIC_API_KEY in your environment first.")

    client = anthropic.Anthropic(api_key=api_key)

    personas_df = pd.read_csv(os.path.join(PROC_DIR, "sampled_personas.csv")).set_index("uuid")
    with open(os.path.join(PROC_DIR, "persona_timelines.json")) as f:
        timelines = json.load(f)

    if args.limit:
        timelines = timelines[: args.limit]

    all_results = []

    for entry in timelines:
        pid = entry["persona_id"]
        if pid not in personas_df.index:
            continue
        persona_row = personas_df.loc[pid]
        summary = persona_summary_from_row(persona_row)

        steps_so_far = []
        for step in entry["timeline"]:
            print(f"[{pid[:8]}] t={step['t']} {step['event_label']} (state={step['latent_state']})")
            posts = call_claude(
                client, summary, steps_so_far, step, n_posts=args.n_posts_per_step
            )
            all_results.append({
                "persona_id": pid,
                "t": step["t"],
                "event_id": step["event_id"],
                "event_label": step["event_label"],
                "latent_state": step["latent_state"],
                "posts": posts,
            })
            steps_so_far.append(step)
            time.sleep(args.sleep)

    out_path = os.path.join(PROC_DIR, "generated_posts.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nWrote {len(all_results)} step-level post batches -> {out_path}")


if __name__ == "__main__":
    main()
