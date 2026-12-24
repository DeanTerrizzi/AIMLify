---
id: docker-cloud
title: Containers and the Cloud
summary: Package code so it runs the same everywhere. Docker images, layers and caching, GPUs in containers, and the cloud building blocks (compute, storage, identity and cost) that every ML job runs on.
minutes: 20
xp: 75
tags: toolkit, docker, containers, cloud, deployment
added: 0.5.0
---

"It works on my machine" is the oldest excuse in software, and ML makes it worse: your model depends on Python, dozens of libraries, the CUDA version and the operating system. **Containers** package all of that into one portable unit, and the **cloud** is where those containers usually run.

## Images and containers

- A **Docker image** is a frozen, read-only snapshot of a filesystem plus a default command: the operating-system basics, Python, your libraries and your code.
- A **container** is a running instance of an image: an isolated process with its own filesystem view. You can start many containers from one image.

Images are described by a **Dockerfile**:

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "serve.py"]
```

Build and run it:

```bash
docker build -t churn-api:1.0 .
docker run -p 8000:8000 churn-api:1.0      # map the container's port 8000 to your machine
```

## Layers and caching

Each instruction in a Dockerfile is a cached step, and the ones that change files add a **layer** to the image. When you rebuild, Docker reuses cached layers until it reaches the first instruction whose inputs changed, then rebuilds that one *and every layer after it*.

That's why the example copies `requirements.txt` and installs packages *before* copying the rest of the code. Your code changes constantly and your dependencies rarely, so most rebuilds reuse the slow `pip install` layer and finish in seconds. Put `COPY . .` first and every one-line code change reinstalls every library.

Other habits that keep images small and safe:

- Start from a slim base image, and add a `.dockerignore` so data, virtual environments and `.git` never get copied in.
- Pin versions, so a rebuild next month gives the same image.
- **Never put secrets in an image.** Anyone who can pull the image can read its layers. Pass secrets at run time from a secrets manager or environment variables.

## GPUs in containers

Containers can use GPUs through the NVIDIA container toolkit (`docker run --gpus all ...`). Start from a CUDA base image that the host's driver supports, or from an official deep-learning framework image, which already has compatible CUDA, cuDNN and framework versions. Version mismatches between the driver, CUDA and the framework are the most common source of GPU pain.

## The cloud in one page

Cloud providers rent you building blocks by the hour or the gigabyte:

| Building block | Examples of use |
|---|---|
| **Compute**: virtual machines, GPU instances, serverless functions | training jobs, model servers, batch scoring |
| **Object storage** (buckets) | datasets, checkpoints, model artefacts: cheap and practically unlimited |
| **Managed databases and warehouses** | features, logs, analytics |
| **Container platforms** (Kubernetes and managed services) | running and autoscaling many containers |
| **Identity and access management (IAM)** | who and what may touch which resource |

Three habits save money and incidents:

- **Least privilege.** Give each job and person only the permissions it needs. A leaked key with admin rights is a disaster; a read-only key to one bucket is a nuisance.
- **Watch the meter.** GPU instances are expensive, and the classic mistake is leaving one idle over a weekend. Set budgets and alerts, and shut down what you don't use. Moving data out of a cloud (egress) also costs money.
- **Use spot (preemptible) instances for training,** which are much cheaper, but checkpoint often, because the provider can take the machine back at short notice.

## Kubernetes, briefly

**Kubernetes** runs containers across a cluster of machines. You declare what you want ("three replicas of this model server, restart them if they crash, add more when CPU use is high") and it keeps reality matching the declaration. Most ML platforms, for both training jobs and model serving, run on it. You don't need to master it early, but you should recognise its vocabulary: pods, deployments, services, autoscaling.

:::exercise
id: toolkit-docker-cache
title: Which layers rebuild?
--- prompt
Model Docker's build cache. Each step of a Dockerfile is a dictionary with an `"instruction"` (text) and a list of the files it `"reads"` (empty for steps that read none).

Write `rebuilt_steps(steps, changed)`. Given the set of `changed` file names, return the list of indices of steps that must be rebuilt: the first step that reads a changed file, **and every step after it**. If no step reads a changed file, return an empty list.

Then write `better_order()`, returning a list of steps that keeps `pip install` cached when only `app.py` changes. Reordering the four steps in `STEPS` isn't enough: you'll need one extra step. The build must stay valid: `FROM` first, and install only after `requirements.txt` has been copied.
--- starter
def rebuilt_steps(steps, changed):
    return []


STEPS = [
    {"instruction": "FROM python:3.12-slim", "reads": []},
    {"instruction": "COPY . .", "reads": ["requirements.txt", "app.py"]},
    {"instruction": "RUN pip install -r requirements.txt", "reads": []},
    {"instruction": "CMD python app.py", "reads": []},
]


def better_order():
    return STEPS
--- solution
def rebuilt_steps(steps, changed):
    for i, step in enumerate(steps):
        if any(f in changed for f in step["reads"]):
            return list(range(i, len(steps)))
    return []


def better_order():
    return [
        {"instruction": "FROM python:3.12-slim", "reads": []},
        {"instruction": "COPY requirements.txt .", "reads": ["requirements.txt"]},
        {"instruction": "RUN pip install -r requirements.txt", "reads": []},
        {"instruction": "COPY . .", "reads": ["requirements.txt", "app.py"]},
        {"instruction": "CMD python app.py", "reads": []},
    ]
--- tests
steps = [
    {"instruction": "FROM python:3.12-slim", "reads": []},
    {"instruction": "COPY . .", "reads": ["requirements.txt", "app.py"]},
    {"instruction": "RUN pip install -r requirements.txt", "reads": []},
    {"instruction": "CMD python app.py", "reads": []},
]
assert rebuilt_steps(steps, {"app.py"}) == [1, 2, 3], "Changing app.py invalidates COPY . . and everything after it, including pip install"
assert rebuilt_steps(steps, {"README.md"}) == [], "A file no step reads changes nothing"
good = better_order()
assert good[0]["instruction"].startswith("FROM"), "FROM must come first"
names = [s["instruction"] for s in good]
pip = next(i for i, n in enumerate(names) if n.startswith("RUN pip"))
assert any("requirements.txt" in s["reads"] for s in good[:pip]), "Copy requirements.txt before installing from it"
assert pip not in rebuilt_steps(good, {"app.py"}), "With a good order, changing app.py keeps pip install cached"
assert pip in rebuilt_steps(good, {"requirements.txt"}), "Changing the requirements must still reinstall"
--- hint
Copy only `requirements.txt` first (a step that reads just that file), run `pip install`, and only then `COPY . .` for the rest of the code.
:::

:::quiz
Q: What is the difference between a Docker image and a container?
+ An image is a frozen template; a container is a running instance of it
- They are the same thing
- A container is the file that describes an image
- An image runs on GPUs and a container on CPUs
E: You build an image once and can start many containers from it.

Q: Why copy requirements.txt and install packages before copying the rest of the code?
+ So the slow install layer stays cached
- pip can't see files that are copied later on
- Docker requires that order in every Dockerfile
- It makes the image smaller and faster to run
E: Docker rebuilds from the first changed layer onwards, so put rarely changing steps first. Code changes often, and dependencies rarely.

Q: Where should an API key used by a container come from?
+ A secrets manager or an environment variable, at run time
- Written into the Dockerfile, so that every copy of the image has the same key
- Copied into the image in a config file
- Hard-coded in the source
E: Anyone who can pull an image can read every layer, so secrets must never be baked in.

Q: You train on cheap spot instances. What must your training script do?
+ Save checkpoints and resume from them
- Use a larger batch size, to finish sooner
- Avoid GPUs
- Run without logging, to save on storage
E: The provider can reclaim spot machines at short notice; checkpoints make that a minor delay instead of lost work.
:::
