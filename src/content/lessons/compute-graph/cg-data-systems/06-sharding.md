---
id: sharding
title: "Sharding: Splitting Data Across Machines"
summary: What to do when data or traffic outgrows one machine. Sharding by key range and by hash, why hash mod N fails, fixed partitions and consistent hashing, hot spots and salting, secondary indexes across shards, rebalancing, request routing, and how embedding tables, vector indexes and training data are sharded.
minutes: 26
xp: 110
tags: sharding, partitioning, consistent-hashing, hot-keys, scalability
added: 0.5.0
---

Replication puts a copy of all the data on every replica. That helps with failures and with read traffic, but not when the data itself is too big for one machine, or when one machine can't absorb all the writes. Then the data must be split. Each piece is called a **shard** (or a partition, region, tablet or vnode, depending on the system), and each record belongs to exactly one shard. Each shard is usually also replicated, so a cluster of machines holds a mix of leader and follower copies of different shards.

The goal of sharding is to spread both data and load evenly. If one shard gets far more than its share, it is **skewed**. A shard with a lot of traffic is a **hot spot**, and with a bad enough hot spot, ten machines go no faster than one.

## Sharding by key range

The simplest scheme gives each shard a contiguous range of keys, like the volumes of an encyclopedia: A–Ce in one shard, Cf–Fa in the next, and so on. The boundaries need not be evenly spaced. They are chosen, by hand or automatically, so that each shard holds about the same amount of data.

Within a shard, keys are kept sorted, so **range queries** are efficient: all events for one sensor during March sit side by side in one shard.

The danger is access patterns that follow the key order. If the key is a timestamp, all of today's writes go to the single shard holding today's range, while the others sit idle. The fix is to put something else first in the key, such as the sensor id, so that writes spread across sensors. The cost: a query for one time range across all sensors must now ask every shard.

Range-sharded systems usually split a shard in two when it grows past a size limit, and merge small neighbours, so the number of shards follows the data. HBase, Bigtable and the distributed SQL databases built on similar ideas work this way.

## Sharding by hash

To spread keys evenly whatever their pattern, shard by a **hash** of the key. A good hash function turns similar keys, such as consecutive timestamps, into numbers scattered evenly across its range, so every shard gets its share.

The obvious way to map a hash to one of $N$ nodes is the remainder, $\text{hash}(k) \bmod N$. It works until $N$ changes. When a tenth node joins, a key stays put only if its hash has the same remainder after dividing by 9 and by 10, which is true for only about a tenth of keys. So **about 90% of the data moves**, when moving a tenth would have been enough. That's a disaster for a database, and for a cache it means losing almost every cached item at once.

Two designs move only what they must.

**Fixed partitions.** Split the hash space into many more partitions than there are nodes, say 1,000 partitions for 10 nodes, and assign whole partitions to nodes. The number of partitions never changes. When a node joins, it takes a fair share of partitions from each of the existing nodes, and only the keys in those partitions move. The partition count must be chosen up front, large enough for the biggest cluster you expect, but not so large that managing the partitions costs too much. Elasticsearch, Riak and Kafka's topic partitions follow this pattern.

**Consistent hashing.** Picture the hash space as a ring, from 0 round to the largest hash value. Each node is placed on the ring at the hash of its name, and each key belongs to the first node found going clockwise from the key's hash. When a node joins, it takes over only the arc of keys just before its position, from one neighbour. When a node leaves, only its keys move, to the next node along. On average, adding the $N$-th node moves $1/N$ of the keys, which is the minimum possible.

With one position per node, though, the arcs between nodes are wildly uneven: some nodes get a sliver of the ring and others a huge stretch. And a node that joins takes all its keys from a single neighbour. Both problems are fixed by **virtual nodes**: each physical node is placed at many points on the ring, often a hundred or more. Each node then owns many small arcs, which average out to a fair share, and a new node takes small pieces from every other node. Amazon's Dynamo and Cassandra use this, and so do many caches and load balancers.

Try all three below, and add nodes one at a time.

:::widget consistent-hashing
:::

Hashing has a price: it destroys the order of the keys, so a range query has to ask every shard. Some systems take a middle path with **compound keys**. Cassandra hashes the first part of the key to choose the shard, and keeps rows sorted within each shard by the rest. A key of `(user_id, timestamp)` sends each user's data to one shard, sorted by time, so "this user's events last week" is a single efficient range scan.

## Hot keys

Hashing spreads *keys* evenly, but not *traffic*. If one key is far more popular than the others, such as a celebrity's profile or a viral post, every request for it goes to the one shard that holds it, whatever the hashing scheme.

Most databases can't fix this automatically, so applications **salt** known hot keys: they append a random suffix between 0 and 99 to the key, which spreads its writes over 100 different keys, and so over many shards. The cost lands on reads, which must now fetch all 100 sub-keys and combine them. This only makes sense for the few keys that are really hot, which means you need to know which ones they are, and keep track as that changes.

## Secondary indexes across shards

A secondary index, such as all orders by `customer_id` when the orders are sharded by `order_id`, doesn't map neatly onto shards. There are two approaches:

- **Local indexes.** Each shard indexes only its own records. Writes stay on one shard, but a query by customer must ask every shard and combine the answers, a **scatter–gather** query. As the first lesson of this module showed, waiting for the slowest of many shards makes the tail latency of every such query worse.
- **Global indexes.** The index is itself sharded, by the indexed value: all entries for customer 4217 live on one index shard, wherever their orders live. Reads go to one place, but a single write may update several index shards, usually asynchronously, so the index lags slightly behind the data.

## Rebalancing and routing

As data grows and nodes are added or fail, shards must move between machines. That **rebalancing** should leave the load even, keep serving reads and writes while data moves, and move no more data than necessary. Doing it fully automatically is convenient but risky: if an overloaded node is mistaken for a dead one, the cluster may start moving its data elsewhere, adding load to everyone at the worst moment. Many operators prefer the system to propose a plan and a person to approve it.

Clients also need to know which node holds which shard. A request can go to any node, which forwards it if needed; to a routing tier that knows the shard map; or directly to the right node, if the client itself knows the map. The map must be kept consistent everywhere, so it usually lives in a coordination service such as ZooKeeper or etcd, built on the consensus algorithms of this module's final lesson.

## Sharding in ML systems

The same ideas appear throughout machine learning infrastructure:

- **Embedding tables.** Recommendation models use embedding tables with billions of rows, one per user or item, which can't fit on one GPU. They are sharded by hashing the id, row-wise across GPUs or parameter servers, or split column-wise. Popular items make some shards much hotter than others, the hot-key problem in a new setting.
- **Vector search.** A vector database usually shards vectors at random. Every query goes to every shard, each returns its own top $k$, and the results are merged: a scatter–gather query whose latency is set by the slowest shard.
- **Training data.** Datasets are split into many files, so that each worker in data-parallel training reads its own subset, and the order can be shuffled cheaply by shuffling files as well as rows. Hashing an id to split training and test sets, so that the same user never lands in both, is sharding by hash in another guise.
- **Online feature stores** shard by entity id, such as the user or the merchant, so that one prediction's features come from one shard.

:::exercise
id: consistent-hashing
title: A consistent-hash ring with virtual nodes
--- prompt
Keys and node points are placed using `h(s)`, a 64-bit hash, which is given.

- `mod_n_node(key, n)`: the node for a key under hash mod N, `h(key) % n`.
- `Ring(vnodes)`: complete `add(node)`, which places the node at `vnodes` points, the hashes of `f"{node}#{i}"` for `i` in `range(vnodes)`; `remove(node)`, which deletes all of its points; and `lookup(key)`, which returns the node owning the first point at or clockwise after `h(key)`, wrapping around to the first point. Keep `self.points` as a sorted list of `(hash, node)` pairs, and use `bisect` so that lookups take logarithmic time.
- `moved_share(before, after, keys)`: the share of `keys` for which the functions `before` and `after` return different nodes.
- `load_imbalance(owners)`: given the list of owners of many keys, the busiest node's count divided by the average count per node.
--- starter
import bisect
import hashlib
from collections import Counter


def h(s):
    return int.from_bytes(hashlib.md5(str(s).encode()).digest()[:8], "big")


def mod_n_node(key, n):
    return h(key) % n


class Ring:
    def __init__(self, vnodes=1):
        self.vnodes = vnodes
        self.points = []

    def add(self, node):
        bisect.insort(self.points, (h(node), node))

    def remove(self, node):
        pass

    def lookup(self, key):
        return self.points[0][1]


def moved_share(before, after, keys):
    return 0.0


def load_imbalance(owners):
    counts = Counter(owners)
    return max(counts.values()) / min(counts.values())
--- solution
import bisect
import hashlib
from collections import Counter


def h(s):
    return int.from_bytes(hashlib.md5(str(s).encode()).digest()[:8], "big")


def mod_n_node(key, n):
    return h(key) % n


class Ring:
    def __init__(self, vnodes=1):
        self.vnodes = vnodes
        self.points = []

    def add(self, node):
        for i in range(self.vnodes):
            bisect.insort(self.points, (h(f"{node}#{i}"), node))

    def remove(self, node):
        self.points = [p for p in self.points if p[1] != node]

    def lookup(self, key):
        i = bisect.bisect_left(self.points, (h(key),))
        if i == len(self.points):
            i = 0
        return self.points[i][1]


def moved_share(before, after, keys):
    keys = list(keys)
    return sum(before(k) != after(k) for k in keys) / len(keys)


def load_imbalance(owners):
    counts = Counter(owners)
    return max(counts.values()) / (len(owners) / len(counts))
--- tests
import copy

keys = [f"user:{i}" for i in range(6000)]

share = moved_share(lambda k: mod_n_node(k, 10), lambda k: mod_n_node(k, 11), keys)
assert 0.85 < share < 0.95, f"With hash mod N, going from 10 to 11 nodes should move about 10/11 of the keys; got {share:.2f}"

ring = Ring(vnodes=100)
for n in range(10):
    ring.add(f"node{n}")
assert len(ring.points) == 1000, f"10 nodes with 100 virtual nodes each should give 1,000 points; got {len(ring.points)}"
assert ring.points == sorted(ring.points), "Keep the points sorted by hash"

top = ring.points[-1][0]
probe = next(k for k in (f"probe{i}" for i in range(100000)) if h(k) > top)
assert ring.lookup(probe) == ring.points[0][1], "A key hashing past the last point belongs to the first point: the ring wraps around"
first = ring.points[0]
assert ring.lookup(next(k for k in (f"probe{i}" for i in range(100000)) if h(k) <= first[0])) == first[1], "A key before the first point belongs to the first point's node"

before = copy.deepcopy(ring)
ring.add("node10")
share = moved_share(before.lookup, ring.lookup, keys)
assert 0.05 < share < 0.14, f"Adding an 11th node should move about 1/11 of the keys; got {share:.2f}"
assert all(ring.lookup(k) == "node10" for k in keys if before.lookup(k) != ring.lookup(k)), "Every key that moves should move to the new node"

after_removal = copy.deepcopy(ring)
after_removal.remove("node3")
assert all(p[1] != "node3" for p in after_removal.points), "remove() should delete all of the node's points"
moved = [k for k in keys if ring.lookup(k) != after_removal.lookup(k)]
assert moved and all(ring.lookup(k) == "node3" for k in moved), "When a node leaves, only its own keys should move"

assert abs(load_imbalance(["a", "a", "b", "c"]) - 1.5) < 1e-12, "a has 2 keys, and the average is 4 / 3 per node, so the imbalance is 1.5"
single = Ring(vnodes=1)
many = Ring(vnodes=200)
for n in range(10):
    single.add(f"node{n}")
    many.add(f"node{n}")
lumpy = load_imbalance([single.lookup(k) for k in keys])
smooth = load_imbalance([many.lookup(k) for k in keys])
assert lumpy > 1.6, f"With one point per node, some nodes own far more of the ring; imbalance {lumpy:.2f}"
assert smooth < 1.25, f"With 200 points per node, the load should be close to even; imbalance {smooth:.2f}"
--- hint
`bisect.bisect_left(self.points, (h(key),))` finds the first point whose hash is at least the key's, because a one-element tuple sorts before any longer tuple that starts with the same number. If the index equals `len(self.points)`, wrap around to 0. The imbalance divides by the average, `len(owners) / number of distinct nodes`, not by the smallest count.
:::

:::quiz
Q: A cache shards keys by hash mod N across 20 servers, and a 21st server is added. Roughly what share of cached keys now map to a different server, in percent?
= 95 ~ 1.5
E: A key stays only if its hash leaves the same remainder for 20 and 21, about 1 key in 21. So about 95% of the cache misses at once.

Q: Why do consistent-hashing systems give each node many virtual nodes?
+ Many small arcs per node even out the load
- To store several replicas of each key
- To make lookups faster
- Because hash functions can't produce enough distinct values otherwise
E: With one point per node, the arcs between points differ hugely in size, and so does each node's share of the keys. With many points, a new node also takes keys from every other node instead of one neighbour.

Q: An IoT database is sharded by key range, and the key is the timestamp of each reading. What goes wrong?
+ All the current writes land on one shard
- Range queries become impossible, even for a single sensor
- The shards can never be split
- Readings from different sensors get mixed up
E: It's the one with the latest time range, and the rest sit idle. Prefixing the key with the sensor id spreads the writes, at the cost of queries across all sensors having to ask every shard.

Q: A celebrity's profile receives 30% of all reads. Which change helps most?
+ Caching and replicating that one record
- Switching from range sharding to hash sharding
- Adding more virtual nodes for each of the servers
- Adding more nodes to the cluster to share the load
E: No hashing scheme can split one key. Its traffic has to be spread deliberately. Salting the key also works.

Q: Orders are sharded by order id, with a local secondary index on customer id in each shard. What does a query for one customer's orders cost?
+ It must ask every shard and wait for the slowest
- It reads one shard
- It reads the index shard for that customer, then each order's shard
- Nothing extra, because the index is global
E: Local indexes make writes cheap and these reads scatter–gather. Global indexes do the reverse.

Q: A ring has 10 nodes with many virtual nodes each, and an 11th joins. Roughly what share of the keys moves, in percent?
= 9.1 ~ 1.5
E: About 1/11 of the keys, all of them to the new node.
:::
