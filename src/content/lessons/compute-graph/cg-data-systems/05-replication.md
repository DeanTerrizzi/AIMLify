---
id: replication
title: "Replication: Leaders, Followers and Quorums"
summary: Keeping copies of the same data on several machines. Leaders and followers, synchronous and asynchronous replication, failover and its traps, replication logs, the anomalies replication lag causes and how to prevent them, multi-leader and leaderless designs, quorums, conflict resolution, version vectors and CRDTs.
minutes: 30
xp: 120
tags: replication, consistency, quorums, failover, version-vectors, crdt
added: 0.5.0
---

A database on one machine is as fast, and as reliable, as that machine. **Replication** stores the whole dataset on several machines instead, for three reasons:

- **Latency:** a copy near each group of users answers them faster.
- **Availability:** if one machine fails, the others carry on.
- **Read throughput:** more copies can serve more reads.

Copying data once is easy. The difficulty is keeping the copies in step while the data keeps changing, with machines and networks failing at the worst moments. There are three families of designs: single-leader, multi-leader and leaderless.

## Leaders and followers

The most common design makes one replica the **leader**. Every write goes to the leader, which applies it and sends the change to the other replicas, the **followers**, as a stream of changes called the **replication log**. Each follower applies the changes in the same order as the leader. Reads can go to any replica that allows them. PostgreSQL, MySQL, MongoDB and Kafka all replicate this way, though MongoDB and Kafka send reads to the leader unless you ask otherwise.

The key choice is when the leader tells the client that a write has succeeded:

- **Synchronous** replication waits until a follower confirms it has the write too. The follower is then guaranteed to be up to date, but every write waits for it, and if it is slow or down, writes stop.
- **Asynchronous** replication confirms as soon as the leader has the write. Writes are fast and never blocked by followers, but if the leader fails before sending a write onwards, that write is lost, even though the client was told it succeeded.

Making every follower synchronous would let any one of them halt the system, so in practice systems use **semi-synchronous** replication, with one synchronous follower and the rest asynchronous. If the synchronous follower falls behind, another takes its place, so that at least two machines always have every confirmed write. Many systems run fully asynchronously anyway, accepting the small risk for the speed.

Adding a new follower can't be done by copying files, since the data changes during the copy. Instead, the new follower takes a consistent **snapshot** of the leader, tied to an exact position in the replication log, copies it, and then replays the log from that position until it has caught up.

## When nodes fail

A follower that crashes or loses its connection simply reconnects and replays the log from the last position it applied. A leader failure is harder, and requires **failover**:

1. **Decide that the leader has failed.** There is no foolproof way to tell a dead machine from a slow one, so systems use a timeout: no response for, say, 30 seconds.
2. **Choose a new leader,** ideally the follower with the most recent data, chosen by an election among the replicas or by a separate controller.
3. **Reconfigure everything** to send writes to the new leader, and make sure the old leader steps down if it comes back.

Each step can go wrong:

- **Lost writes.** With asynchronous replication, the new leader may not have the old leader's last writes. They are usually discarded, which breaks the promise made to the clients. It's worse if other systems, such as a cache or a search index, already acted on them.
- **Split brain.** If the old leader didn't really die, but was cut off and then returns, two nodes may both believe they are the leader and accept conflicting writes. Systems guard against this by **fencing** the old leader, which the consensus lesson covers.
- **The timeout.** Too long, and the system is down for longer than it needs to be. Too short, and a load spike that slows the leader triggers a failover, which adds more load at the worst moment.

These traps are why some teams still prefer to fail over by hand.

## The replication log

Followers need a description of every change. There are three common kinds:

- **Statements:** the leader sends the SQL statements it executed. Simple, but statements containing non-deterministic functions such as `NOW()` or `RANDOM()` produce different results on each replica.
- **The storage engine's own log:** the leader ships its write-ahead log, byte for byte. The copies are exact, but the log describes disk blocks, so every replica must run the same storage format, which makes upgrades harder.
- **Logical (row-based) logs:** a separate log describing changes at the level of rows: the values of an inserted row, the key of a deleted one, the new values of an updated one. It is independent of the storage format, and other programs can read it.

That last property makes logical logs much more than a replication mechanism. Reading them is called **change data capture**, and it is how changes in a database flow into caches, search indexes, data warehouses and feature pipelines, which the next module covers.

## Replication lag

With asynchronous followers, a follower is a little behind the leader: usually milliseconds, but seconds or minutes when the system is busy or the network is struggling. If writes stopped, the followers would eventually catch up, so this is called **eventual consistency**. But "eventually" comes with no bound, and in the meantime, users can see strange things. Three guarantees prevent the worst of them.

**Read your own writes.** A user changes their profile, reloads the page, and the read goes to a follower that hasn't received the change yet. Their edit seems to have vanished. Ways to prevent this:

- Read anything the user may have changed, such as their own profile, from the leader.
- For a short time after a user writes, send all of their reads to the leader.
- Remember the log position of the user's last write, and read only from replicas that have caught up to it. If the user has several devices, that position must be shared between them.

**Monotonic reads.** A user reads from an up-to-date replica, then from a lagging one, and sees time go backwards: a comment appears, then disappears. The fix is to send each user's reads to the same replica, chosen for example by a hash of the user id.

**Consistent prefix reads.** Readers should see writes in the order they happened. This breaks when data is split across shards that replicate independently: a reply can become visible before the message it replies to. Keeping causally related data on the same shard, or tracking which writes depend on which, prevents it.

Replication lag shows up in ML systems too. A model server that reads features from a follower 2 seconds behind is using features 2 seconds older than their timestamps claim, so freshness monitoring should include the lag. And the opposite advice applies to training: bulk reads for training data should go to followers or snapshots, where lag is harmless, because a large export run against the leader can slow down production.

:::widget replication
:::

## Multi-leader replication

A single leader means every write in the world must reach one machine. **Multi-leader** replication allows several leaders, each accepting writes and replicating them to the others. It fits three situations:

- **Several datacentres,** each with its own leader, so that writes are fast locally and a datacentre can fail without stopping writes elsewhere.
- **Clients that work offline,** such as calendar and note apps. Every device's local copy acts as a leader, and changes sync when it reconnects.
- **Collaborative editing,** where every user's copy of the document accepts changes at once.

The price is **write conflicts**: two leaders can accept conflicting changes to the same data at the same time, and each finds out only later. There are several ways to handle them:

- **Avoid them:** send all writes for a given record to the same leader, such as the user's home datacentre.
- **Last write wins (LWW):** attach a timestamp to each write and keep the latest. This is simple and widely used, but it silently throws away one of two concurrent writes, and it trusts the clocks of different machines, which can disagree by more than the time between the writes.
- **Keep both** and let the application merge them. A shopping cart can merge by taking the union of the items, but then removed items come back unless removals are recorded too.
- **Use data structures that merge automatically.** **Conflict-free replicated data types (CRDTs)** are counters, sets, maps and text sequences designed so that concurrent updates always merge to the same result, in any order. Collaborative editors such as those built on Automerge and Yjs use them.

## Leaderless replication

A **leaderless** system has no leader. The client, or a coordinator acting for it, sends each write to several replicas and each read to several replicas. Amazon's Dynamo paper (2007) popularised the approach, and Cassandra, ScyllaDB and Riak follow it.

The rules are set by three numbers: data is stored on $n$ replicas, a write counts as successful once $w$ of them confirm it, and a read asks the replicas and uses the first $r$ answers, keeping the newest version among them. If

$$w + r > n$$

then any $w$ replicas and any $r$ replicas must share at least one member, so every read includes at least one replica that has the latest successful write. A common setting is $n = 3$ with $w = r = 2$, which keeps working with one replica down; $n = 5$ with $w = r = 3$ survives two. Smaller quorums, with $w + r \le n$, make reads and writes faster and more available at the cost of occasionally stale reads. The lab above shows how occasionally: it falls quickly as time passes since the write.

Replicas that missed writes, because they were down or slow, are brought up to date in two ways. **Read repair:** when a read sees that one replica returned an older version, it writes the newer version back to it. **Anti-entropy:** a background process compares replicas and copies whatever is missing. Comparing terabytes byte by byte would be far too slow, so replicas compare **Merkle trees**, trees of hashes over ranges of keys, and descend only into ranges whose hashes differ.

Quorums are not a guarantee of strong consistency. Two concurrent writes can arrive at replicas in different orders. A write that succeeded on fewer than $w$ replicas is reported as failed but not undone. During a network partition, some systems accept writes on replicas outside the usual set (a **sloppy quorum**). And a replica restored from an old backup can bring old data back. Treat $w + r > n$ as "usually up to date". Real guarantees need consensus, the subject of the last lesson in this module.

## Concurrent writes and version vectors

Two writes are **concurrent** if neither knew about the other when it was made, whatever their timestamps say. Otherwise one **happened before** the other, and the later one may safely replace the earlier. Wall-clock times can't tell the two cases apart, so replicated systems track causality directly.

A **version vector** keeps one counter per replica. When a replica accepts a write, it increments its own counter, and every version of the data carries the vector at the time it was written. To compare two versions:

- If every counter in A is less than or equal to the matching counter in B, A **happened before** B, and B can replace it.
- If A has some counter bigger than B's, and B has some counter bigger than A's, they are **concurrent**. Neither may be thrown away, so both are kept as **siblings**, and the next writer must merge them.

Merging two vectors takes the larger of each pair of counters. A client that reads siblings, merges their values and writes back the result tags its write with the merged vector, so the new version supersedes both siblings. The same element-wise maximum is the merge of the simplest CRDT, the **grow-only counter**: each replica counts its own increments, and the counter's value is the sum.

:::exercise
id: version-vectors
title: Version vectors, siblings and read repair
--- prompt
A version vector is a dict from replica name to counter; a missing replica counts as 0. A version is a pair `(clock, value)`.

- `compare(a, b)`: return `"equal"`, `"before"` (a happened before b), `"after"` or `"concurrent"`.
- `merge_clocks(a, b)`: the element-wise maximum of the two vectors.
- `siblings(versions)`: keep the versions that no other version supersedes, in their original order, and keep only one copy of versions with equal clocks.
- `quorum_read(responses)`: `responses` maps each replica that answered a read to the version it returned. Return `(sibs, stale)`, where `sibs` are the siblings among the responses, and `stale` is the sorted list of replicas whose version some sibling supersedes, which read repair must update.
--- starter
def compare(a, b):
    # Compares the totals, which can't detect concurrent writes.
    total_a, total_b = sum(a.values()), sum(b.values())
    if total_a == total_b:
        return "equal"
    return "before" if total_a < total_b else "after"


def merge_clocks(a, b):
    return {**a, **b}


def siblings(versions):
    # Keeps only the version with the biggest total: effectively last write wins.
    return [max(versions, key=lambda v: sum(v[0].values()))]


def quorum_read(responses):
    return siblings(list(responses.values())), []
--- solution
def compare(a, b):
    keys = set(a) | set(b)
    a_le_b = all(a.get(k, 0) <= b.get(k, 0) for k in keys)
    b_le_a = all(b.get(k, 0) <= a.get(k, 0) for k in keys)
    if a_le_b and b_le_a:
        return "equal"
    if a_le_b:
        return "before"
    if b_le_a:
        return "after"
    return "concurrent"


def merge_clocks(a, b):
    return {k: max(a.get(k, 0), b.get(k, 0)) for k in set(a) | set(b)}


def siblings(versions):
    keep = []
    for i, (clock, value) in enumerate(versions):
        superseded = any(compare(clock, other) == "before" for j, (other, _) in enumerate(versions) if j != i)
        duplicate = any(compare(clock, kept) == "equal" for kept, _ in keep)
        if not superseded and not duplicate:
            keep.append((clock, value))
    return keep


def quorum_read(responses):
    sibs = siblings(list(responses.values()))
    stale = sorted(r for r, (clock, _) in responses.items() if any(compare(clock, s) == "before" for s, _ in sibs))
    return sibs, stale
--- tests
assert compare({"A": 1}, {"A": 1}) == "equal"
assert compare({"A": 1}, {"A": 2}) == "before"
assert compare({"A": 2, "B": 1}, {"A": 2}) == "after", "A replica missing from a vector counts as 0"
assert compare({"A": 2, "B": 0}, {"A": 1, "B": 1}) == "concurrent", f"Each vector is ahead on one replica, so the writes are concurrent; got {compare({'A': 2, 'B': 0}, {'A': 1, 'B': 1})!r}"
assert compare({}, {"B": 3}) == "before"
assert compare({"A": 3, "B": 1}, {"A": 1, "B": 3}) == "concurrent", "Equal totals don't make two versions equal"
assert merge_clocks({"A": 2, "B": 1}, {"A": 1, "C": 4}) == {"A": 2, "B": 1, "C": 4}

base = ({"phone": 1}, ["milk"])
phone = ({"phone": 2}, ["milk", "eggs"])
laptop = ({"phone": 1, "laptop": 1}, ["milk", "bread"])
sibs = siblings([base, phone, laptop])
assert [v for _, v in sibs] == [["milk", "eggs"], ["milk", "bread"]], f"Both offline edits survive as siblings, and the original list they replaced is dropped. Got {[v for _, v in sibs]}"
assert len(siblings([phone, phone, base])) == 1, "Keep one copy of versions with equal clocks"

clock = merge_clocks(phone[0], laptop[0])
clock["phone"] += 1
merged = (clock, ["bread", "eggs", "milk"])
assert siblings([phone, laptop, merged]) == [merged], "A write tagged with the merged clock supersedes both siblings"

responses = {"r1": phone, "r2": base, "r3": laptop}
sibs, stale = quorum_read(responses)
assert sorted(v for _, v in sibs) == [["milk", "bread"], ["milk", "eggs"]], "The read should return both concurrent versions"
assert list(stale) == ["r2"], f"Only r2 holds a superseded version and needs read repair; got {stale}"
sibs, stale = quorum_read({"a": merged, "b": phone, "c": merged})
assert sibs == [merged] and list(stale) == ["b"], f"Expected one sibling and b to repair; got {sibs}, {stale}"
assert compare({"A": 1}, {}) == "after" and compare({}, {"A": 1}) == "before", "A missing replica counts as 0, so even one write puts a version ahead"
old, new, side = ({"a": 1}, "old"), ({"a": 2}, "new"), ({"b": 1}, "side")
sibs, stale = quorum_read({"r9": old, "r2": new, "r5": side, "r1": old})
assert [v for _, v in sibs] == ["new", "side"] and list(stale) == ["r1", "r9"], f"r1 and r9 hold a version that one sibling supersedes, which is enough to make it stale; sort their names. Got {stale}"
--- hint
Compare counter by counter over the union of the keys, using `.get(k, 0)`. A is before B if every counter of A is at most B's and they aren't equal; if neither vector is at most the other, the versions are concurrent. A version is a sibling if no *other* version's clock is strictly after it.
:::

:::quiz
Q: With asynchronous replication, the leader confirms a write to the client and then crashes before sending it to any follower. A follower is promoted. What happens to the write?
+ It is lost, even though the client was told it succeeded
- The new leader fetches it from the old leader's disk
- It is replayed from the client's own log
- The client's next read restores it
E: That is the price of asynchronous replication. A synchronous follower would have had the write before it was confirmed.

Q: A user edits their profile and reloads the page. The edit is missing, then appears a few seconds later. Which guarantee was missing?
+ Read-your-writes consistency
- Monotonic reads
- Consistent prefix reads
- Durability
E: The reload was served by a follower that hadn't caught up. Reading the user's own data from the leader, or from a replica that has caught up to their last write, prevents it.

Q: With n = 5 replicas, which setting guarantees that reads overlap writes and keeps both reads and writes working with two replicas down?
+ w = 3, r = 3
- w = 5, r = 1
- w = 2, r = 2
- w = 4, r = 2
E: 3 + 3 > 5, and three replicas remain when two are down. w = 5 stops writes if any replica is down, w = 4 if two are, and 2 + 2 is not more than 5.

Q: How do the version vectors {A: 2, B: 0} and {A: 1, B: 1} relate?
+ They are concurrent: each is ahead on one replica
- The first happened before the second
- The second happened before the first
- They are equal, since both sum to 2
E: Neither vector is at most the other on every counter, so both versions must be kept as siblings.

Q: Why is "last write wins" risky?
+ It silently discards one of the writes
- It needs a leader to work, which may be unreachable
- It keeps too many versions of each value
- It only works with synchronous replication
E: When writes are truly concurrent, one of them disappears without anyone being told. It also relies on different machines' clocks agreeing.

Q: What is split brain?
+ Two nodes both believe they are the leader, and both accept writes
- A follower that has fallen far behind the leader
- A read that sees data from two different versions
- A network split that makes every node read-only
E: It typically happens when a leader that was declared dead comes back, and is prevented by fencing the old leader.
:::
