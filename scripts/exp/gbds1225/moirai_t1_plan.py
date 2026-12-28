"""Queue Moirai history validation once the Chronos mechanism queue completes."""
from preflight import ROOT, destination
from moirai_t1_validation import BATCH, RATES, TASKS, key
from next_queue_plan import QUEUE as CHRONOS
from queue_plan import marker
from scripts.tools.exp_runtime.run import write_json


QUEUE = "gbds1225-queue/moirai-t1-validation-v1"


def main():
    dest = destination(QUEUE)
    dest.mkdir(parents=True, exist_ok=True)
    jobs = [
        dict(key=f"{BATCH}/{key(task, optimizer, rate)}", slots=1,
             command=["moirai_t1_validation.py", "--task", str(task), "--optimizer",
                      optimizer, "--lr", str(rate)], depends=[marker(CHRONOS)])
        for task in TASKS for optimizer, rates in RATES.items() for rate in rates
    ]
    jobs.append(dict(key=BATCH, slots=1, command=["moirai_t1_validation.py", "--freeze"],
                     depends=[marker(job["key"]) for job in jobs]))
    write_json(dest / "plan.json", dict(project=str(ROOT), max_slots=4, jobs=jobs, reserved_slots=[]))


if __name__ == "__main__":
    main()
