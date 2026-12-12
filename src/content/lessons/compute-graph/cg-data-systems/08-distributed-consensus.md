---
id: distributed-consensus
title: "Distributed Systems: Faults, Clocks and Consensus"
summary: Why distributed systems are hard, and how they still agree. Unreliable networks, clocks and paused processes, fencing tokens, linearisability and what the CAP theorem really says, causality and Lamport clocks, consensus and how Raft elects leaders and commits log entries, and the coordination services built on it.
minutes: 30
xp: 120
tags: distributed-systems, consensus, raft, clocks, linearizability, cap
added: 0.5.0
---

On a single computer, things mostly either work or don't. A program that crashes stops; memory doesn't occasionally return the wrong value. A distributed system is different: some parts work while others are broken, often in ways no one can see, and the parts must still cooperate. This **partial failure** is what makes distributed systems hard. This lesson covers the three things you can't rely on, and how systems agree on anything anyway.

## Networks are unreliable

Machines in a datacentre talk over networks that make almost no promises. A request you send may be lost, may wait in a queue, or may arrive long after you've given up on it; the reply may be lost too. If you get no reply, you can't tell which of these happened, or whether the other machine crashed, is overloaded, or did the work and couldn't say so.

The only tool is a **timeout**: after some time without a reply, assume the worst. Choosing it is a trade-off with no right answer. A short timeout declares nodes dead while they are merely slow, which triggers failovers that add load at the worst moment. A long one leaves users waiting while a dead node is still trusted. Network delays vary because of queueing, in switches, in the operating system and in the application, so the delay is heavy-tailed exactly when the system is busy. Many systems measure response times continuously and adjust their timeouts to what they observe.

## Clocks are unreliable

Every machine has two kinds of clock:

- **Time-of-day clocks** return the current date and time. They are synchronised over the network with NTP, so they can jump forwards or backwards when corrected, and two machines' clocks can disagree by milliseconds, or by much more if synchronisation is misconfigured.
- **Monotonic clocks** only ever move forwards. They are right for measuring how long something took, and meaningless for comparing times between machines.

So timestamps from different machines can't be trusted to order events. If two writes happen 3 ms apart on machines whose clocks differ by 5 ms, "last write wins" may keep the earlier one, silently discarding the later. Google's Spanner takes clock uncertainty seriously: its TrueTime API returns an interval guaranteed to contain the true time, kept narrow with GPS receivers and atomic clocks in every datacentre, and a transaction waits out the uncertainty before committing, so that timestamps order transactions correctly.

## Processes pause

A running process can stop for seconds at any moment without knowing it: a garbage-collection pause, a virtual machine being suspended or migrated, the operating system swapping memory to disk, or a laptop lid closing. When it resumes, it carries on from where it was, unaware that time has passed.

This breaks a common pattern. A node holds a **lease**, a lock that expires after, say, 10 seconds, which makes it the leader or the only writer to some resource. It checks that the lease is still valid, then pauses for 15 seconds, then writes. Meanwhile the lease expired, another node acquired it, and now two nodes believe they hold it.

The fix is a **fencing token**. Every time the lock service grants the lease, it also issues a number that increases with each grant. Every write to the protected resource carries the token, and the resource rejects any write with a token lower than one it has already seen. The paused node's write carries an old token, so it is refused, however confident the node is.

The general lesson: a node can't trust its own judgement about whether it is alive, whether it is the leader, or what time it is. Decisions are made by a **majority** of nodes, and a node that finds itself outvoted must accept it.

## Linearisability

The strongest consistency model for a single piece of data is **linearisability**: the system behaves as if there were only one copy of the data, and every operation took effect instantly at some moment between its start and its end. Once any client has seen a new value, every later read, by any client, sees it too.

Some things need it. A leader-election lock must be linearisable, or two nodes could both win. So must a uniqueness constraint, such as "this username is taken". And so must any process that signals through two channels at once: if a web server stores an uploaded image and then sends a message to a resizing worker, the worker may fetch the image from a replica that doesn't have it yet.

Linearisability has a cost. The **CAP theorem** is usually quoted as "pick two of consistency, availability and partition tolerance", which is misleading, because network partitions aren't optional. Its real content is narrower: **when the network is partitioned**, a system must choose between staying linearisable (refusing requests on the side that can't reach a majority) and staying available (answering, possibly with stale data). The bigger everyday cost is latency: a linearisable read or write must hear from a majority of replicas, so it is at least a network round trip away from fast, even when nothing is wrong. That is why many systems settle for weaker guarantees.

## Ordering and causality

Many guarantees in earlier lessons were really about order: a reply should never appear before its message, and a replica should apply writes in the order they were made. Often a **causal** order is enough: if one event could have influenced another, everyone should see them in that order, while unrelated events may appear in any order.

**Lamport timestamps** give a simple way to order events consistently with causality. Each node keeps a counter. It increments the counter for every event, and attaches the counter to every message it sends. When a node receives a message, it sets its counter to the larger of its own value and the message's, plus one. Ordering events by (counter, node id) then gives a total order in which every event comes after everything that could have caused it. Lamport timestamps can't tell you whether two events were concurrent; version vectors, from the replication lesson, can.

A total order is enough for some problems and not others. To enforce a uniqueness constraint, a node must know, *at the moment it decides*, that no other node has claimed the username with a lower timestamp, which it can't know without asking everyone. That needs **total order broadcast**: a way to deliver every message to every node, reliably, in the same order. Total order broadcast is how replicated logs work: if every replica applies the same writes in the same order, every replica ends in the same state, a technique called **state machine replication**. And building total order broadcast turns out to be equivalent to the central problem of distributed systems: consensus.

## Consensus

**Consensus** means getting several nodes to agree on a value, such as who the leader is or which write goes next in the log, so that:

- every node that decides, decides the same value;
- the value was proposed by one of the nodes;
- once decided, the decision is never changed;
- every node that doesn't crash eventually decides.

In 1985, Fischer, Lynch and Paterson proved that in a fully asynchronous system, where messages can be delayed without limit, no deterministic algorithm can guarantee all four if even one node may crash. Practical algorithms get round this the same way everyone does, with timeouts. They never compromise on agreement (safety); they only stall when the network behaves very badly (liveness).

The best-known algorithms are Paxos (from Leslie Lamport), Zab (used by ZooKeeper) and **Raft**, which was designed in 2014 specifically to be understandable. Raft works like this.

**Terms and leaders.** Time is divided into numbered **terms**, and each term has at most one leader. Followers expect regular heartbeats from the leader. A follower that hears nothing for a randomised timeout becomes a **candidate**: it starts a new term, votes for itself, and asks the others for their votes. Each node votes for at most one candidate per term, and a candidate that collects votes from a majority becomes leader. The randomised timeouts make it unlikely that several candidates split the vote, and if they do, a new term begins.

**Log replication.** Clients send commands to the leader, which appends them to its log and sends them to the followers. An entry is **committed** once it is stored on a majority of nodes. Committed entries are applied to the state machine, and are never lost or changed, even if the leader crashes.

**Safety.** Two rules make that guarantee hold:

- **Voting.** A node refuses to vote for a candidate whose log is less up to date than its own: one whose last entry has a lower term, or the same term but a lower index. Any committed entry is on a majority, and a winning candidate needs votes from a majority, so the two majorities overlap. At least one voter has the entry, and it would refuse a candidate without it. So every new leader already has every committed entry.
- **Committing.** A leader counts replicas only for entries **from its own term**. An entry left over from an earlier term may be stored on a majority and still be overwritten by a future leader, in a subtle sequence of crashes described in the Raft paper. A leader therefore commits an old entry only indirectly, by committing a newer entry from its own term after it, which commits everything before it.

Majorities determine how many failures a cluster survives. With $2f + 1$ nodes, a majority remains after any $f$ failures. Three nodes survive one failure and five survive two. A fourth node adds no tolerance, since a majority of four is three, so clusters use odd sizes.

$$\text{failures tolerated} = \left\lfloor \frac{n - 1}{2} \right\rfloor$$

## Coordination services

Implementing consensus correctly is notoriously hard, so almost nobody does it themselves. Instead, systems use a **coordination service**: ZooKeeper, etcd or Consul. Each is a small, strongly consistent key–value store, replicated by consensus over three or five nodes, that holds a little critical data in memory. They provide:

- **Locks and leases with fencing tokens,** for electing a leader among the nodes of a larger system;
- **Membership and failure detection:** which nodes are alive, using sessions that expire when a node stops sending heartbeats;
- **Configuration and shard maps,** with notifications when they change, so that every node routes requests the same way.

These services are slow for bulk data and not meant for it. They are the small, reliable core that larger, faster, less consistent systems lean on.

## Where ML meets consensus

- **Kubernetes,** which runs most training and serving infrastructure, stores its entire cluster state in etcd. When etcd struggles, the whole cluster can no longer schedule anything.
- **Distributed training** needs every worker to find the others and agree on who is in the job. PyTorch's elastic training uses a **rendezvous** store for this, which can be backed by etcd.
- **Checkpoints and model pointers.** "The latest checkpoint" or "the model in production" is a single pointer that several processes may try to update. Update it atomically, with a compare-and-set or a lease and fencing token, so that a slow, paused worker can't overwrite a newer checkpoint with an older one.
- **Schedulers and leader election.** A training scheduler or a parameter-server shard often runs with standbys, and exactly one must be active at a time, which is leader election again.

:::exercise
id: raft-rules
title: Raft's voting and commit rules
--- prompt
Implement the rules that make Raft safe. Log indices start at 1, and a log is described by the list of the terms of its entries.

- `majority(n)`: the smallest number of nodes that is a majority of `n`.
- `log_up_to_date(cand_last_term, cand_last_index, my_last_term, my_last_index)`: whether a voter may vote for a candidate. The candidate's log is at least as up to date if its last term is higher, or if the terms are equal and its last index is at least as high.
- `commit_index(match_index, log_terms, current_term, commit)`: the leader's new commit index. `match_index` lists, for every node including the leader, the highest index known to be stored there. Return the largest index `N` above the current `commit` that is stored on a majority of nodes and whose entry is from `current_term`. If there is none, return `commit` unchanged.
- `FencedStore`: complete `write(token, value)`, which accepts the write and returns `True` only if `token` is at least the highest token it has seen. Otherwise it returns `False` and keeps the old value.
--- starter
def majority(n):
    return n // 2


def log_up_to_date(cand_last_term, cand_last_index, my_last_term, my_last_index):
    return cand_last_index >= my_last_index


def commit_index(match_index, log_terms, current_term, commit):
    # Commits whatever the median node has, whatever its term.
    return sorted(match_index)[len(match_index) // 2]


class FencedStore:
    def __init__(self):
        self.value = None
        self.highest = -1

    def write(self, token, value):
        self.value = value
        return True
--- solution
def majority(n):
    return n // 2 + 1


def log_up_to_date(cand_last_term, cand_last_index, my_last_term, my_last_index):
    if cand_last_term != my_last_term:
        return cand_last_term > my_last_term
    return cand_last_index >= my_last_index


def commit_index(match_index, log_terms, current_term, commit):
    need = majority(len(match_index))
    for n in range(len(log_terms), commit, -1):
        stored_on = sum(m >= n for m in match_index)
        if stored_on >= need and log_terms[n - 1] == current_term:
            return n
    return commit


class FencedStore:
    def __init__(self):
        self.value = None
        self.highest = -1

    def write(self, token, value):
        if token < self.highest:
            return False
        self.highest = token
        self.value = value
        return True
--- tests
assert [majority(n) for n in [1, 2, 3, 4, 5, 6, 7]] == [1, 2, 2, 3, 3, 4, 4], f"Expected [1, 2, 2, 3, 3, 4, 4]; got {[majority(n) for n in [1, 2, 3, 4, 5, 6, 7]]}"

assert log_up_to_date(3, 5, 3, 5) is True, "Identical logs: the candidate is as up to date"
assert log_up_to_date(3, 7, 3, 5) is True
assert log_up_to_date(3, 4, 3, 5) is False, "Same last term, shorter log: refuse"
assert log_up_to_date(4, 2, 3, 9) is True, "A higher last term wins, even with a shorter log"
assert log_up_to_date(2, 9, 3, 1) is False, "A longer log with an older last term is less up to date"

# Five nodes, leader in term 4. Index 3 (from term 2) is stored on three nodes, a majority,
# but a leader may only commit entries from its own term by counting replicas.
terms = [1, 1, 2, 4]
got = commit_index([4, 3, 3, 1, 1], terms, 4, 1)
assert got == 1, f"Index 3 is on a majority, but it is from term 2, and the leader is in term 4: counting replicas must not commit it. Expected 1, got {got}"
got = commit_index([4, 4, 4, 1, 1], terms, 4, 1)
assert got == 4, f"Index 4 is from the current term and on three of five nodes, so it commits, and index 3 with it. Expected 4, got {got}"
got = commit_index([5, 5, 4, 4, 1], [1, 1, 2, 4, 4], 4, 1)
assert got == 4, f"Index 5 is on only two nodes; index 4 is on four. Expected 4, got {got}"
assert commit_index([3, 3, 0], [1, 2, 2], 2, 0) == 3, "In a three-node cluster, two nodes are a majority"
assert commit_index([4, 1, 1], [1, 1, 2, 4], 4, 4) == 4, "The commit index never goes backwards"
assert commit_index([2, 2, 2], [1, 1], 1, 0) == 2

store = FencedStore()
assert store.write(33, "checkpoint-100") is True
assert store.write(34, "checkpoint-200") is True, "A newer lease holder with a higher token may write"
assert store.write(33, "checkpoint-150") is False, "A paused old leader's write, with token 33, must be refused"
assert store.value == "checkpoint-200", f"The refused write must not change the value; got {store.value!r}"
assert store.write(34, "checkpoint-300") is True, "The current holder can keep writing with its own token"
--- hint
A majority of `n` is `n // 2 + 1`. For the commit index, walk down from the end of the log towards `commit`, and stop at the first index that is stored on a majority (`sum(m >= n for m in match_index)`) and whose term, `log_terms[n - 1]`, is the current term.
:::

:::quiz
Q: How many node failures can a five-node consensus cluster survive while still making progress?
= 2 ~ 0
E: A majority of five is three, so up to two nodes can fail.

Q: Why does a storage service check fencing tokens on every write?
+ So that a node that paused and lost its lease, without knowing it, can't overwrite data written by the new holder
- To encrypt the data
- To make writes faster
- To decide which replica is the leader
E: The token increases with every grant of the lease, so the old holder's writes carry a lower number and are refused.

Q: What does the CAP theorem actually say?
+ During a network partition, a system must choose between staying linearisable and staying available
- A system can provide at most two of consistency, availability and partition tolerance at any time
- Distributed systems can never be consistent
- Partitions can be avoided with a good enough network
E: Partitions happen whether you choose them or not. The choice is how to behave when one does.

Q: In Raft, why does a node refuse to vote for a candidate whose log is less up to date than its own?
+ It guarantees that whoever wins already has every committed entry
- It makes elections faster
- It prevents two elections in the same term
- It stops followers from becoming candidates
E: Committed entries are on a majority, and winning needs a majority of votes, so some voter holds every committed entry and would refuse a candidate without it.

Q: Why do consensus clusters have an odd number of nodes?
+ An extra node that makes the count even adds no fault tolerance: four nodes survive one failure, like three
- Even numbers make elections impossible
- Raft only works with odd numbers of nodes
- Odd numbers make the log shorter
E: A majority of four is three, so four nodes tolerate one failure, and every write has to wait for more nodes.

Q: Which clock should you use to measure how long a request took?
+ A monotonic clock
- The time-of-day clock
- The clock of the server that answered
- A Lamport timestamp
E: Time-of-day clocks can jump when they are synchronised. Monotonic clocks only move forwards.

Q: What can't Lamport timestamps tell you?
+ Whether two events were concurrent
- Which of two causally related events came first
- A total order of all events
- Which node an event happened on
E: Every pair of events gets an order, including unrelated ones, so concurrency is invisible. Version vectors can detect it.
:::
