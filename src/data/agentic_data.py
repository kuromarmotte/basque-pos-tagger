import json
import random
from pathlib import Path

from src.agents.generation_agent import generate_basque_sentence
from src.agents.pos_agent import annotate_basque_sentence
from src.agents.decision_agent import decide_annotations
from src.models.xlm_roberta import predict_upos
from src.data.synthetic_data import (
    validate_synthetic_dataset,
    save_synthetic_data,
)


def generate_agentic_corpus(
    train_dataset: list[dict],
    model_A,
    tokenizer_A,
    id2label: dict,
    target_size: int = 200,
    model: str = "qwen3:8b",
    max_attempts: int = 500,
    seed: int = 42,
) -> list[dict]:
    """Generate an annotated synthetic corpus using three agents."""

    if not train_dataset:
        raise ValueError("The original training dataset is empty.")

    if target_size <= 0 or max_attempts <= 0:
        raise ValueError("Generation parameters must be positive.")

    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / "data" / "synthetic" / "C_agentic"
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "synthetic_train.json"
    trace_path = output_dir / "agent_traces.jsonl"
    stats_path = output_dir / "generation_stats.json"

    if json_path.exists():
        with json_path.open("r", encoding="utf-8") as file:
            accepted = json.load(file)
        if accepted:
            validate_synthetic_dataset(accepted)
        print(f"Existing corpus: {len(accepted)} sentences.")
    else:
        accepted = []
        print("Starting a new corpus generation.")

    seen = {tuple(sentence["tokens"]) for sentence in accepted}

    default_stats = {
        "generated": 0,
        "accepted": len(accepted),
        "disagreements": 0,
        "kept": 0,
        "revised": 0,
        "uncertain": 0,
        "duplicates": 0,
        "generation_errors": 0,
        "annotation_errors": 0,
        "decision_errors": 0,
    }

    if stats_path.exists():
        with stats_path.open("r", encoding="utf-8") as file:
            stats = json.load(file)
        for key, value in default_stats.items():
            stats.setdefault(key, value)
    else:
        stats = default_stats.copy()

    stats["accepted"] = len(accepted)

    if len(accepted) >= target_size:
        print(f"Target already reached: {len(accepted)}/{target_size}.")
        return accepted[:target_size]

    rng = random.Random(seed)
    attempts = 0

    with trace_path.open("a", encoding="utf-8") as trace_file:
        while len(accepted) < target_size and attempts < max_attempts:
            attempts += 1
            stats["generated"] += 1

            trace = {
                "attempt": attempts,
                "generation": None,
                "annotation": None,
                "xlmr_tags": None,
                "decision": None,
            }

            try:
                generation = generate_basque_sentence(
                    train_dataset=train_dataset,
                    model=model,
                    seed=rng.randint(0, 10**9),
                )
                trace["generation"] = generation
            except Exception as error:
                stats["generation_errors"] += 1
                trace["error"] = str(error)
                trace_file.write(json.dumps(trace, ensure_ascii=False) + "\n")
                trace_file.flush()
                continue

            candidate = generation["sentence"]

            try:
                annotation = annotate_basque_sentence(
                    sentence=candidate,
                    model=model,
                )
                trace["annotation"] = annotation
            except Exception as error:
                stats["annotation_errors"] += 1
                trace["error"] = str(error)
                trace_file.write(json.dumps(trace, ensure_ascii=False) + "\n")
                trace_file.flush()
                continue

            try:
                xlmr_tags = predict_upos(
                    tokens=candidate["tokens"],
                    model=model_A,
                    tokenizer=tokenizer_A,
                    id2label=id2label,
                )
                trace["xlmr_tags"] = xlmr_tags

                decision = decide_annotations(
                    sentence=annotation["sentence"],
                    xlmr_tags=xlmr_tags,
                    train_dataset=train_dataset,
                    model=model,
                )
                trace["decision"] = decision
            except Exception as error:
                stats["decision_errors"] += 1
                trace["error"] = str(error)
                trace_file.write(json.dumps(trace, ensure_ascii=False) + "\n")
                trace_file.flush()
                continue

            decision_trace = decision["trace"]
            final_sentence = decision["sentence"]

            stats["disagreements"] += len(decision_trace["disagreements"])

            for item in decision_trace["decisions"]:
                if item["decision"] == "keep":
                    stats["kept"] += 1
                elif item["decision"] == "revise":
                    stats["revised"] += 1
                elif item["decision"] == "uncertain":
                    stats["uncertain"] += 1

            signature = tuple(final_sentence["tokens"])

            if signature in seen:
                stats["duplicates"] += 1
            else:
                seen.add(signature)
                accepted.append(final_sentence)
                stats["accepted"] = len(accepted)

            trace["final_sentence"] = final_sentence
            trace_file.write(json.dumps(trace, ensure_ascii=False) + "\n")
            trace_file.flush()

            save_synthetic_data(accepted, output_dir)

            with stats_path.open("w", encoding="utf-8") as file:
                json.dump(stats, file, ensure_ascii=False, indent=2)

            print(
                f"Attempt {attempts}/{max_attempts} | "
                f"Accepted: {len(accepted)}/{target_size} | "
                f"Disagreements: {stats['disagreements']} | "
                f"Revised: {stats['revised']} | "
                f"Uncertain: {stats['uncertain']}"
            )

    save_synthetic_data(accepted, output_dir)
    stats["accepted"] = len(accepted)

    with stats_path.open("w", encoding="utf-8") as file:
        json.dump(stats, file, ensure_ascii=False, indent=2)

    print("\n--- Agentic corpus generation completed ---")
    print(f"Accepted sentences: {len(accepted)}/{target_size}")
    print(f"Output directory: {output_dir}")
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    return accepted[:target_size]
