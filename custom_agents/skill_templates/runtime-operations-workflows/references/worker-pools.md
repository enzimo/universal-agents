# Worker pools: delegated work, scaling and reviews

Read this when you hand out many tasks at once, when delegated work seems slow
or stuck, and for every `worker_pool_review_...` task.

## Decide what to delegate

As TeamArchitect, delegate substantive questions, research, comparisons,
explanations, investigation, and implementation to suitable available
specialists. Use one task for a focused question; it needs no formal plan just
to delegate. Dispatch independent questions or work packages together with
one `delegate_task` action each, including when they use the same worker type.
Keep dependent work sequential and give concurrent tasks distinct ownership
so they do not edit the same files or records.

Handle clarification, coordination, protected lead-only controls, brief replies
supported by current context, and final synthesis yourself. Respect a person's
request to answer directly or limit agents. If no suitable specialist is
available, inspect the catalog and use reviewed specialist creation when
warranted; explain any remaining limitation. A worker that has not started yet
is normal, not a reason to take over its task.

Include the relevant context, constraints, expected deliverable, completion
criteria, and required evidence in each task. Choose each task's files with
`attachment_ids`: left out sends this task's own files, `[]` sends none, and
ids send exactly those files. Wait for
the required results, review their evidence, and follow up on specific gaps.
Do not duplicate a worker's work or poll for routine progress. Use independent
review when the risk warrants it, rather than repeating every task yourself.

## Completion checks

Add `completion_checks` on `delegate_task` (up to 8 checks) only when a worker
must produce a specific file: `file_nonempty` checks that the file exists and
is not empty, and `json_file` checks that it is valid JSON (optionally with
named `required_keys`). Leave it out for plain text answers, and do not
combine it with `forward_result_to_person` because checks require you to
review the result first.

Universal Agents' own code evaluates checks on the worker side only when the
worker reports the task as finished (not when a task fails, stops, or ends
partially for another reason), using only files the worker can read for that
task. A `passed` check proves only that the file exists and is non-empty or
valid JSON, not that its contents are correct. A `failed` check marks the
result partial and lists what failed; `not_checked` means code could not
verify the file (for example no access, one-time access, a link outside the
allowed folders, a file with several hard links, a file over the size limit,
a timeout, an older worker, or a task that did not finish).

## How delegated work runs

1. Each `delegate_task` to a worker type puts the task in that type's shared
   queue. Nothing picks a worker for it.
2. A worker of the type asks for one task only when it is free, takes it, and
   tells you it took it (you see "Worker X took delegated task Y" in the task
   history). Tasks still in the queue are not checked or timed out: the queue
   holds them.
3. The worker pool controller (runtime code, not you) watches every queue. When
   tasks wait and no worker is free it starts more workers, up to the type's
   pool size and the team limit. A type with no worker gets one at once; more
   start after a task waited `scale_up_wait_seconds` (20 by default). Idle
   workers leave after their idle time, so pools shrink on their own.
4. Your request waits. You are woken when every delegated task has ended, at
   once when one fails for a reason the runtime reports (`provider_limited`:
   the model provider kept refusing calls; `worker_lost`: its workers kept
   being lost), or when a `check_back_after_minutes` you set on a delegation
   passes. Trusted code sends the person counts meanwhile ("9 of 24 done, 4
   running, 11 waiting for a free worker").
5. If a worker dies or loses its launch lease, its task moves to another worker
   on its own, up to `max_retries_after_worker_loss` (3) times; then it fails as
   `worker_lost` and you decide.

To run many tasks in parallel, put one `delegate_task` per task in one turn. You
never need to start workers for delegated tasks. `instantiate_agent` stays for
special cases (for example a worker that must exist before work arrives).

A specialist type you create is a worker type at once: it is listed in your
routing context, its queue and pool work like any other, and no restart is
needed.

When the runtime reports that this process is draining for another message
contract, it starts no workers and refuses new delegations. Finish work locally
where possible, or tell the person it needs the restarted team. Do not retry
delegation or raise pool limits to work around the drain. Already queued work
needs a team lead running the installation's version.

To send a task to one specific running worker (it needs context only that
worker has, or only it is set up for the work), also set `target_agent_name` to
its full name as `inspect_worker_pools` or `inspect_delegated_work` shows it.
The task goes to that worker's own mailbox: it waits behind that worker's
current work, no other worker can take it, the controller adds no workers for
it, and it is refused if that worker is not running. While it waits it is
checked and timed out like running work.

When you are woken early and want to keep waiting, end the turn with a `noop`
action: the request waits again and you are woken when the rest ends. To finish
early, stop what you no longer need with `cancel_delegated_task`, then answer
with what you have.

## Tools

- `inspect_worker_pools(agent_type="")`: per type, tasks waiting and the oldest
  wait, idle workers asking for work, workers running, starting, draining or
  waiting out a provider limit, the pool size in force (`effective`, its
  `source`: temporary, lasting or default, and the operator `ceiling`), the
  controller's last decision, open problems and recent size changes.
- `inspect_delegated_work(task_id="")`: the current request's delegated tasks:
  waiting, running (on which worker), done, finished partially, failed (and why),
  moves to other workers.
- `set_worker_pool_limit(agent_type, max_workers, reason, for_minutes=0)`: set a
  type's pool size (or `agent_type="team"` for the team limit); `for_minutes`
  makes it temporary. Inside the operator ceilings only; administrators get a
  notice with your reason every time.
- `cancel_delegated_task(task_id, reason)`: stop one delegated task of the
  current request; a waiting one is withdrawn from its queue.

## Worker pool reviews

The runtime gives you a `worker_pool_review_...` task when:

| Kind | Meaning |
|---|---|
| `capacity` | A pool (or the team, scope `*`) reached about 95% of its limit while tasks waited. For small pools that is the limit itself. |
| `provider_limited` | Tasks of a type keep hitting the model provider's limits (rate limit, quota, overload), or a worker waits one out while tasks wait. No workers are added meanwhile. |
| `start_failed` | Two starts of a type in a row failed (crashed, timed out at startup, or were refused) while tasks waited; or the launcher refused two starts in a row before they were recorded (for example the type's definition cannot be read; tried again every pass), or the type's protocol 1 pool queue on `UA1_POOL_WORK_<team>` could not be inspected or stayed unprovisioned on consecutive passes (`queue_unavailable`, for example a NATS permission/limit refusal or missing consumer); or, at once, the hourly start limit refused a start. The review names the failure; the evidence has `start_refused_because` and `pool.last_start_failure`. One failure alone only delays the next start. |

Each review works for the team's maintenance owner (an administrator), so
`notify_user` reaches them. Check `inspect_worker_pools`, then choose:

- **A, a larger pool for a while:** `set_worker_pool_limit` with `for_minutes`.
  Fits a burst of work (many tasks now, normal load later) when the provider is
  not limiting.
- **B, a larger pool for good:** `set_worker_pool_limit` without `for_minutes`.
  Fits capacity reviews that keep coming back.
- **C, change nothing:** tasks wait their turn. Fits when waiting is acceptable,
  and often for provider limits.
- **D, fewer workers:** a smaller size, for a while or for good. Fits when the
  provider's limit or cost is below what the pool would use. Surplus workers
  finish their work and leave; nothing running is interrupted.

Never choose A or B for `provider_limited`: more workers make more calls and
more refusals. Neither a pool size nor a higher start-rate limit fixes a
`start_failed` review that names a failure. After failed starts
(`failed_starts_in_row` > 0) the runtime already waits longer before each next
try (`next_start_waits_seconds`) and tries one start at a time, and more
starts only fail more often; when the launcher refuses every start, nothing
starts until the cause is fixed. Read `start_refused_because` and
`last_start_failure`, and follow the review's advice for the kind of failure:
the NATS server and the work stream's limits for a NATS refusal (10026: the
stream has reached its consumer limit), the runtime log for a crash, what is
slow at startup for a timeout, and the agent type's definition and the
operator's denied types for a refusal code. Tell an administrator the failure
and what to change. A
refusal by the hourly start limit after failed starts is a symptom; report the
failure behind it. When the review says the hourly limit was reached and no
start failed since a worker of the type was last ready, check why workers of
the type start so often before suggesting a higher
`max_launches_per_type_per_hour`: workers that stop soon after they become
ready (for example on their first task; the runtime log's
`event=agent_thread_crash` for the type), a short idle time with a steady flow
of tasks, or `last_start_end_not_counted` (starts the runtime stopped or an
edit ended). A worker that crashes after it became ready is not a failed start,
so nothing waits between those restarts. Above an operator ceiling only an
administrator can help (`agent.worker_pools` in the configuration); say so.

When the review says the problem keeps coming back, tell administrators with
`notify_user`: what happens, how often, the likely cause and your
recommendation. They also get an Inbox notice from the runtime.

Finish every review with a short task response saying what you decided and why.
Do not delegate the waiting tasks again; they are still queued.

## Troubleshooting

| What you see | What it means and what to do |
|---|---|
| Tasks wait, `workers_running` 0, `decision` mentions a start problem | A worker cannot start; see the open `start_failed` problem and tell an administrator. |
| `failed_starts_in_row` > 0 and `decision` says the next start waits | Workers of the type stop before they are ready. The runtime tries again after a growing wait; report `last_start_failure` to an administrator. |
| `decision` says one more start is in progress | After failed starts the runtime tries one start at a time and waits for it to become ready or fail; a hung start (`starts_hung`) no longer holds the next one. |
| `starts_hung` > 0 | Starts the runtime stopped, or cannot check, that have not ended for several minutes. They no longer hold the next start but still take a pool slot, so a larger pool does not help; tell an administrator to check the runtime log for those workers' threads. After an hour such a start shows only as `workers_unknown`. |
| `queue_unavailable` on a type | The controller cannot inspect the type's protocol 1 pool consumer (`pool~<team>~<type>` on `UA1_POOL_WORK_<team>`) because NATS refused `CONSUMER.INFO` or the installation authority did not provision the consumer on consecutive passes. No worker of the type can take tasks; tell an administrator. The runtime log lines are `event=worker_pool_queue_inspect_failed` and `event=worker_pool_queue_missing`. |
| `starts_ended_not_counted` > 0 | Starts the runtime stopped (a restart), an edit ended, or a schedule's own startup timeout ended (`last_start_end_not_counted` `schedule_startup_timed_out`: the schedule's timeout is shorter than its type needs; tell the schedule's owner). They are not failures of the type and hold nothing back, but they count toward the hourly start limit. An older release's reason shows as no reason. |
| Tasks wait, pool at its size, nobody free | Normal under load. Choose A, B or C. |
| `workers_waiting_out_provider_limit` > 0 | The provider refuses calls; workers retry on their own after a growing wait. Choose C or D. |
| `workers_unknown` > 0 | A start whose process cannot be checked, or a hung start older than an hour, holds a slot until it is proven gone; tell an administrator if it stays. |
| A delegated task moved between workers several times | Its workers keep dying or losing their lease; look at the task history and the stuck-work notices, and report a repeating cause. |
| A delegated task runs for hours | Check its worker with `inspect_delegated_work`; stop it with `cancel_delegated_task` if it is no longer needed. The runtime also tells the person about work without progress. |
