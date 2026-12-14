"""Seed one ready job in an isolated test database through the production insert."""


async def queued_fact_job(manager, session_id, messages):
    db = await manager._get_db()
    await manager._insert_important_info_job(
        db, session_id, messages, user_id=0, start_idx=1, end_idx=len(messages), now="2000-01-01T00:00:00",
    )
    await db.commit()
    job, _ = await manager._load_next_important_info_job()
    return job
