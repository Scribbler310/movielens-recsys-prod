"""Redis key layout and scores for the online feature store (shared by the streaming job, parity and the API)."""

TS_SCALE = 1_000_000  # movieIds are < 1e6; ts * 1e6 + movieId < 2**53 for any date before year 2255


def history_key(user_id: int) -> str:
    return f"u:{user_id}:pos"


def last_key(user_id: int) -> str:
    return f"u:{user_id}:last"


def history_score(ts: int, movie_id: int) -> int:
    """Sorted-set score: event time, then movieId as tie-break, matching the batch features' order
    (time desc, movieId desc). Redis breaks equal scores by member *text*, which disagrees with numeric
    order when a user rates several movies in the same second (TROUBLESHOOTING T13)."""
    if not 0 <= movie_id < TS_SCALE:
        raise ValueError(f"movieId {movie_id} out of range for the score encoding")
    return ts * TS_SCALE + movie_id


def score_ts(score: float) -> int:
    return int(score) // TS_SCALE
