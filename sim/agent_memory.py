"""Small durable episodic memory shared by the web supervisor and AgentOS worker."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path
from typing import Any


def _memory_file(runtime_root: Path) -> Path:
    return Path(runtime_root) / 'memory' / 'episodes.jsonl'


def append_episode(runtime_root: Path, episode: dict[str, Any]) -> None:
    """Append one terminal task record, deduplicated by task ID under a file lock."""
    path = _memory_file(runtime_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    task_id = str(episode.get('task_id', ''))
    with path.open('a+', encoding='utf-8') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        stream.seek(0)
        for line in stream:
            try:
                existing = json.loads(line)
            except ValueError:
                continue
            if task_id and existing.get('task_id') == task_id:
                return
        stream.seek(0, 2)
        stream.write(json.dumps(episode, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        import os
        os.fsync(stream.fileno())


def recent_episodes(runtime_root: Path, limit: int = 4) -> list[dict[str, Any]]:
    """Return compact, newest-first task experiences for the next planning prompt."""
    path = _memory_file(runtime_root)
    if not path.is_file():
        return []
    try:
        with path.open('r', encoding='utf-8') as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH)
            records = []
            for line in stream:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if isinstance(record, dict):
                    records.append(record)
    except OSError:
        return []
    return list(reversed(records[-max(0, limit):])) if limit else []
