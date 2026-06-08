from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List


projectRoot = Path(__file__).resolve().parent.parent
defaultDbPath = projectRoot / "data" / "bandit.db"


@contextmanager
def getDbConnection(dbPath: Path = defaultDbPath) -> Iterator[sqlite3.Connection]:
    dbPath.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(dbPath))
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initDatabase(dbPath: Path = defaultDbPath) -> None:
    with getDbConnection(dbPath) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS arm_stats (
                arm_id TEXT PRIMARY KEY,
                selection_count INTEGER NOT NULL DEFAULT 0,
                reward_count INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS event_log (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                arm_id TEXT NOT NULL,
                reward INTEGER NOT NULL DEFAULT 0,
                algorithm_type TEXT NOT NULL,
                decision_id TEXT,
                decision_source TEXT,
                is_exploration INTEGER,
                epsilon_used REAL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        ensureEventLogColumn(connection, "decision_id", "TEXT")
        ensureEventLogColumn(connection, "decision_source", "TEXT")
        ensureEventLogColumn(connection, "is_exploration", "INTEGER")
        ensureEventLogColumn(connection, "epsilon_used", "REAL")


def ensureEventLogColumn(
    connection: sqlite3.Connection, columnName: str, columnType: str
) -> None:
    existingColumns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(event_log)").fetchall()
    }
    if columnName in existingColumns:
        return
    connection.execute(f"ALTER TABLE event_log ADD COLUMN {columnName} {columnType}")


def upsertArmStats(
    connection: sqlite3.Connection,
    armId: str,
    selectionCount: int,
    rewardCount: int,
) -> None:
    connection.execute(
        """
        INSERT INTO arm_stats (arm_id, selection_count, reward_count, updated_at)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(arm_id) DO UPDATE SET
            selection_count = excluded.selection_count,
            reward_count = excluded.reward_count,
            updated_at = CURRENT_TIMESTAMP
        """,
        (armId, selectionCount, rewardCount),
    )


def saveSelectionAndStats(
    armId: str,
    selectionCount: int,
    rewardCount: int,
    algorithmType: str,
    decisionId: str | None = None,
    decisionSource: str | None = None,
    isExploration: bool | None = None,
    epsilonUsed: float | None = None,
    dbPath: Path = defaultDbPath,
) -> None:
    with getDbConnection(dbPath) as connection:
        upsertArmStats(connection, armId, selectionCount, rewardCount)
        connection.execute(
            """
            INSERT INTO event_log (
                event_type, arm_id, reward, algorithm_type,
                decision_id, decision_source, is_exploration, epsilon_used
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "selection",
                armId,
                0,
                algorithmType,
                decisionId,
                decisionSource,
                None if isExploration is None else int(isExploration),
                epsilonUsed,
            ),
        )


def saveRewardAndStats(
    armId: str,
    selectionCount: int,
    rewardCount: int,
    reward: int,
    algorithmType: str,
    decisionId: str | None = None,
    decisionSource: str | None = None,
    isExploration: bool | None = None,
    epsilonUsed: float | None = None,
    dbPath: Path = defaultDbPath,
) -> None:
    with getDbConnection(dbPath) as connection:
        upsertArmStats(connection, armId, selectionCount, rewardCount)
        connection.execute(
            """
            INSERT INTO event_log (
                event_type, arm_id, reward, algorithm_type,
                decision_id, decision_source, is_exploration, epsilon_used
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "reward",
                armId,
                reward,
                algorithmType,
                decisionId,
                decisionSource,
                None if isExploration is None else int(isExploration),
                epsilonUsed,
            ),
        )


def fetchArmStats(dbPath: Path = defaultDbPath) -> List[Dict[str, int]]:
    with getDbConnection(dbPath) as connection:
        rows = connection.execute(
            """
            SELECT arm_id, selection_count, reward_count, updated_at
            FROM arm_stats
            ORDER BY arm_id
            """
        ).fetchall()
    return [
        {
            "armId": row["arm_id"],
            "selectionCount": row["selection_count"],
            "rewardCount": row["reward_count"],
            "updatedAt": row["updated_at"],
        }
        for row in rows
    ]


def fetchEventTimeline(
    limitCount: int = 2000, dbPath: Path = defaultDbPath
) -> List[Dict[str, str | int]]:
    with getDbConnection(dbPath) as connection:
        rows = connection.execute(
            """
            SELECT event_id, event_type, arm_id, reward, algorithm_type, created_at
                 , decision_id, decision_source, is_exploration, epsilon_used
            FROM event_log
            ORDER BY event_id
            LIMIT ?
            """,
            (limitCount,),
        ).fetchall()
    return [
        {
            "eventId": row["event_id"],
            "eventType": row["event_type"],
            "armId": row["arm_id"],
            "reward": row["reward"],
            "algorithmType": row["algorithm_type"],
            "decisionId": row["decision_id"],
            "decisionSource": row["decision_source"],
            "isExploration": row["is_exploration"],
            "epsilonUsed": row["epsilon_used"],
            "createdAt": row["created_at"],
        }
        for row in rows
    ]


def loadStatsAsBanditInput(dbPath: Path = defaultDbPath) -> Dict[str, Dict[str, int]]:
    statsRows = fetchArmStats(dbPath=dbPath)
    return {
        row["armId"]: {
            "selectionCount": int(row["selectionCount"]),
            "successCount": int(row["rewardCount"]),
        }
        for row in statsRows
    }
