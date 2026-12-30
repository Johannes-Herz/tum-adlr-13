from pathlib import Path


def actor_checkpoint(run_dir: Path) -> Path:
    best = run_dir / "best.pt"
    return best if best.is_file() else run_dir / "ppo_actor.pt"
