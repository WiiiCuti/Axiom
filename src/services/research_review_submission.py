"""Shared durable review submission for API and autonomous program callers."""


def submit_project_review(
    *,
    projects,
    jobs,
    project_id,
    actor_id,
    job_id,
    topic,
    max_results=10,
    execution_mode="autonomous",
    conversation_id=None,
    literature_context=None,
):
    link = projects.project_for_job(job_id)
    if link is not None:
        if link["project_id"] != project_id or link["topic"] != topic or link["requested_by"] != actor_id:
            raise ValueError("Review submission identity conflicts with an existing job")
    else:
        projects.link_review_job(project_id, job_id, actor_id, "project_review", topic, max_results, conversation_id)
    # A crash between creating the link and the execution row is recoverable:
    # the caller replays the same deterministic job ID, not a fresh UUID.
    status = jobs.get_status(job_id)
    if (
        status is not None
        and literature_context is not None
        and status.get("literature_context", {}) != literature_context
    ):
        raise ValueError("Review submission literature context conflicts with an existing job")
    if status is None:
        options = {"literature_context": literature_context} if literature_context else {}
        jobs.create_job(job_id, actor_id, "researcher", topic, max_results, execution_mode, **options)
    return job_id
