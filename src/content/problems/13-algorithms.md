---
topic: algorithms
---

:::problem
id: algo-two-sum
title: Two Sum
difficulty: 1
tags: python, hash map
--- prompt
Implement `two_sum(nums, target)`, returning the indices `(i, j)` with `i < j` of two numbers that add up to `target`, or `None` if there are none. Aim for $O(n)$ time.
--- starter
def two_sum(nums, target):
    return None
--- reference
def two_sum(nums, target):
    seen = {}
    for j, x in enumerate(nums):
        if target - x in seen:
            return (seen[target - x], j)
        seen.setdefault(x, j)
    return None
--- tests
assert two_sum([2, 7, 11, 15], 9) == (0, 1), "2 + 7 = 9"
assert two_sum([3, 2, 4], 6) == (1, 2), "Don't use the same element twice"
assert two_sum([3, 3], 6) == (0, 1), "Duplicates are fine"
assert two_sum([1, 2, 3], 100) is None, "Return None when there is no pair"
big = list(range(200000))
assert two_sum(big, 399997) == (199998, 199999), "Must be fast on large inputs: use a hash map"
--- hint
As you scan, store each value's index in a dict and check whether `target - x` has already been seen.
--- solution
A single pass with a hash map from value to index finds the complement in $O(1)$ average time per element: $O(n)$ overall, versus $O(n^2)$ for checking every pair.
:::

:::problem
id: algo-top-k-frequent
title: Top-k Frequent Tokens
difficulty: 1
tags: python, heap, counting
--- prompt
Implement `top_k_frequent(tokens, k)`, returning the `k` most frequent tokens, most frequent first, breaking ties alphabetically.
--- starter
def top_k_frequent(tokens, k):
    return tokens[:k]
--- reference
from collections import Counter
import heapq

def top_k_frequent(tokens, k):
    counts = Counter(tokens)
    return [t for t, _ in heapq.nsmallest(k, counts.items(), key=lambda kv: (-kv[1], kv[0]))]
--- tests
toks = "the cat and the dog and the bird".split()
assert top_k_frequent(toks, 2) == ["the", "and"], "the (3), then and (2)"
assert top_k_frequent(toks, 4) == ["the", "and", "bird", "cat"], "Break ties alphabetically"
assert top_k_frequent(["x"], 3) == ["x"], "Return fewer than k when there are fewer distinct tokens"
--- hint
Count with `collections.Counter`, then select with `heapq.nsmallest` using the key `(-count, token)`.
--- solution
Counting is $O(n)$; selecting the top $k$ of $m$ distinct tokens with a heap is $O(m \log k)$, better than a full sort when $k \ll m$. This exact task builds vocabularies for tokenisers and finds the most common errors in evaluation logs.
:::

:::problem
id: algo-merge-intervals
title: Merge Overlapping Intervals
difficulty: 2
tags: python, sorting, intervals
--- prompt
Implement `merge_intervals(intervals)` for a list of `[start, end]` pairs (inclusive). Return the merged, non-overlapping intervals sorted by start. Intervals that touch, such as `[1, 3]` and `[3, 5]`, merge.
--- starter
def merge_intervals(intervals):
    return intervals
--- reference
def merge_intervals(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out
--- tests
assert merge_intervals([[1, 3], [8, 10], [2, 6], [15, 18]]) == [[1, 6], [8, 10], [15, 18]], "Merge overlaps"
assert merge_intervals([[1, 3], [3, 5]]) == [[1, 5]], "Touching intervals merge"
assert merge_intervals([[5, 6], [1, 10]]) == [[1, 10]], "Sort first; containment merges too"
assert merge_intervals([]) == [], "Empty in, empty out"
assert merge_intervals([[1, 2], [4, 6], [5, 8], [7, 9], [20, 21]]) == [[1, 2], [4, 9], [20, 21]], "Compare each interval with the last merged one, which may itself have grown"
assert merge_intervals([[1, 2], [4, 10], [5, 6]]) == [[1, 2], [4, 10]], "An interval inside the last merged one adds nothing"
--- hint
Sort by start. Then each interval either extends the last merged one (if it starts before that one ends) or begins a new one.
--- solution
Sorting costs $O(n \log n)$ and one linear pass merges. The same pattern merges GPU reservation windows, de-duplicates annotated spans in text and combines time ranges of outages in monitoring data.
:::

:::problem
id: algo-lru-cache
title: An LRU Cache
difficulty: 2
tags: python, design, caching
--- prompt
Implement a class `LRUCache(capacity)` with `get(key)` (return the value or `-1`) and `put(key, value)`. When inserting into a full cache, evict the **least recently used** key. Both operations should be $O(1)$. A `get` counts as a use.
--- starter
class LRUCache:
    def __init__(self, capacity):
        self.data = {}

    def get(self, key):
        return self.data.get(key, -1)

    def put(self, key, value):
        self.data[key] = value
--- reference
from collections import OrderedDict

class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = OrderedDict()

    def get(self, key):
        if key not in self.data:
            return -1
        self.data.move_to_end(key)
        return self.data[key]

    def put(self, key, value):
        if key in self.data:
            self.data.move_to_end(key)
        self.data[key] = value
        if len(self.data) > self.capacity:
            self.data.popitem(last=False)
--- tests
c = LRUCache(2)
c.put(1, "a")
c.put(2, "b")
assert c.get(1) == "a", "Key 1 is present"
c.put(3, "c")
assert c.get(2) == -1, "Key 2 was least recently used, so it was evicted"
assert c.get(1) == "a" and c.get(3) == "c", "Keys 1 and 3 remain"
c.put(1, "z")
c.put(4, "d")
assert c.get(3) == -1 and c.get(1) == "z" and c.get(4) == "d", "Updating a key counts as a use"
--- hint
`collections.OrderedDict` keeps insertion order and supports `move_to_end` and `popitem(last=False)` in $O(1)$.
--- solution
An ordered dict (a hash map plus a doubly linked list) gives $O(1)$ lookups and $O(1)$ reordering. LRU caches appear in ML serving for embedding lookups, prompt or prefix caches and feature caches; interviewers often ask you to build the linked list by hand.
:::

:::problem
id: algo-lower-bound
title: Find the Bucket with Binary Search
difficulty: 2
tags: python, binary search
--- prompt
Implement `lower_bound(arr, x)` for a sorted list, returning the first index `i` with `arr[i] >= x` (or `len(arr)` if there is none), in $O(\log n)$ time, without using the `bisect` module.
--- starter
def lower_bound(arr, x):
    for i, v in enumerate(arr):
        if v > x:
            return i
    return len(arr)
--- reference
def lower_bound(arr, x):
    lo, hi = 0, len(arr)
    while lo < hi:
        mid = (lo + hi) // 2
        if arr[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo
--- tests
a = [1, 3, 3, 5, 8]
assert lower_bound(a, 3) == 1, "First index of an existing value"
assert lower_bound(a, 4) == 3, "Insertion point for a missing value"
assert lower_bound(a, 0) == 0 and lower_bound(a, 9) == 5, "Handle both ends"
assert lower_bound([], 1) == 0, "Empty list"
big = list(range(0, 2000000, 2))
assert lower_bound(big, 1999999) == 1000000, "Should be logarithmic, not a scan"
--- hint
Maintain a half-open range `[lo, hi)` that always contains the answer, and shrink it by half each step.
--- solution
Binary search with a half-open interval avoids off-by-one errors. It's used to bucket continuous features into quantile bins, to find thresholds on sorted scores and to search a sorted list of checkpoint steps.
:::

:::problem
id: algo-grid-bfs
title: Shortest Path in a Grid
difficulty: 2
tags: python, bfs, graphs
--- prompt
Implement `shortest_path(grid, start, goal)` where `grid` is a list of strings with `#` for walls and `.` for open cells, and `start` and `goal` are `(row, col)` tuples. Moving one step up, down, left or right costs 1. Return the length of the shortest path, or `-1` if the goal is unreachable.
--- starter
def shortest_path(grid, start, goal):
    return abs(start[0] - goal[0]) + abs(start[1] - goal[1])
--- reference
from collections import deque

def shortest_path(grid, start, goal):
    R, C = len(grid), len(grid[0])
    q = deque([(start, 0)])
    seen = {start}
    while q:
        (r, c), d = q.popleft()
        if (r, c) == goal:
            return d
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] != "#" and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append(((nr, nc), d + 1))
    return -1
--- tests
g = ["....", ".##.", "....", "#..."]
assert shortest_path(g, (0, 0), (2, 3)) == 5, "Go around the wall"
assert shortest_path(g, (0, 0), (0, 0)) == 0, "Start equals goal"
blocked = [".#.", "##.", "..."]
assert shortest_path(blocked, (0, 0), (2, 2)) == -1, "Walled-in start: unreachable"
maze = [".#...", ".#.#.", "...#."]
assert shortest_path(maze, (0, 0), (0, 4)) == 8, "Follow the maze: down, along the bottom, up through the middle column, then right"
assert shortest_path(["..."], (0, 2), (0, 0)) == 2 and shortest_path([".", ".", "."], (2, 0), (0, 0)) == 2, "Left and up are moves too"
assert shortest_path([".#", "#."], (0, 0), (1, 1)) == -1, "Diagonal moves aren't allowed"
import random
rng = random.Random(4)
for _ in range(40):
    n_rows, n_cols = rng.randint(2, 5), rng.randint(2, 6)
    grid = ["".join("#" if rng.random() < 0.3 else "." for _ in range(n_cols)) for _ in range(n_rows)]
    cells = [(r, c) for r in range(n_rows) for c in range(n_cols) if grid[r][c] == "."]
    if len(cells) < 2:
        continue
    start, goal = rng.sample(cells, 2)
    dist = {start: 0}
    for _ in cells:  # a slow check: keep lowering each cell's distance to 1 more than its nearest neighbour's
        for r, c in cells:
            near = [dist[p] + 1 for p in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)) if p in dist]
            if near:
                dist[r, c] = min(near + [dist.get((r, c), 99)])
    got = shortest_path(grid, start, goal)
    assert got == dist.get(goal, -1), f"From {start} to {goal} in {grid}, expected {dist.get(goal, -1)}, got {got}"
--- hint
Breadth-first search explores cells in order of distance, so the first time you reach the goal is the shortest path. Use `collections.deque` and a visited set.
--- solution
BFS is $O(RC)$ for an unweighted grid. With weighted edges you'd use Dijkstra's algorithm. The gridworld lab's agent learns similar paths by trial and error; BFS solves them directly because the environment is known.
:::

:::problem
id: algo-topo-sort
title: Order a Pipeline's Steps
difficulty: 2
tags: python, graphs, topological sort
--- prompt
A data pipeline's steps have dependencies. Implement `pipeline_order(deps)`, where `deps` maps each step to the list of steps it depends on (every step appears as a key). Return a list of all steps in an order where each step comes after its dependencies, choosing alphabetically among steps that are ready; return `None` if there's a cycle.
--- starter
def pipeline_order(deps):
    return sorted(deps)
--- reference
import heapq

def pipeline_order(deps):
    indeg = {s: len(d) for s, d in deps.items()}
    users = {s: [] for s in deps}
    for s, d in deps.items():
        for p in d:
            users[p].append(s)
    ready = [s for s, n in indeg.items() if n == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        s = heapq.heappop(ready)
        order.append(s)
        for u in users[s]:
            indeg[u] -= 1
            if indeg[u] == 0:
                heapq.heappush(ready, u)
    return order if len(order) == len(deps) else None
--- tests
deps = {"train": ["features", "labels"], "features": ["clean"], "labels": ["clean"], "clean": ["ingest"], "ingest": [], "evaluate": ["train"]}
assert pipeline_order(deps) == ["ingest", "clean", "features", "labels", "train", "evaluate"], "Dependencies first, alphabetical among ready steps"
assert pipeline_order({"a": ["b"], "b": ["a"]}) is None, "A cycle can't be ordered"
assert pipeline_order({"z": [], "y": [], "x": ["z"]}) == ["y", "z", "x"], "Pick the alphabetically first ready step each time"
--- hint
Kahn's algorithm: count each step's unmet dependencies, start with steps that have none, and as each step is scheduled, decrement the count of the steps that depend on it. A min-heap keeps the ready set in alphabetical order.
--- solution
Kahn's algorithm runs in $O(V + E)$ (plus $O(\log V)$ per heap operation). If some steps never become ready, there's a cycle. Workflow orchestrators such as Airflow and build tools such as Make rest on the same idea: a step runs once everything it depends on has finished.
:::

:::problem
id: algo-longest-unique
title: Longest Substring Without Repeats
difficulty: 2
tags: python, sliding window, strings
--- prompt
Implement `longest_unique(s)`, returning the length of the longest substring of `s` with no repeated characters, in $O(n)$ time.
--- starter
def longest_unique(s):
    return len(set(s))
--- reference
def longest_unique(s):
    last = {}
    best = start = 0
    for i, ch in enumerate(s):
        if ch in last and last[ch] >= start:
            start = last[ch] + 1
        last[ch] = i
        best = max(best, i - start + 1)
    return best
--- tests
assert longest_unique("abcabcbb") == 3, "abc"
assert longest_unique("bbbbb") == 1, "b"
assert longest_unique("pwwkew") == 3, "wke"
assert longest_unique("") == 0, "Empty string"
assert longest_unique("abba") == 2, "Don't move the window's start backwards"
assert longest_unique("dvdf") == 3 and longest_unique("abcadef") == 6, "After a repeat, the window starts just past the earlier copy: vdf, bcadef"
--- hint
Keep a window `[start, i]` with no repeats and remember each character's last position. When you meet a repeat inside the window, jump `start` past its previous occurrence.
--- solution
The sliding-window technique visits each character once: $O(n)$ time and $O(\min(n, \text{alphabet}))$ space. The same pattern solves many "longest or shortest window satisfying a condition" problems.
:::

:::problem
id: algo-edit-distance
title: Edit Distance
difficulty: 3
tags: python, dynamic programming, strings
--- prompt
Implement `edit_distance(a, b)`: the minimum number of single-character insertions, deletions and substitutions needed to turn string `a` into string `b` (the Levenshtein distance).
--- starter
def edit_distance(a, b):
    return abs(len(a) - len(b))
--- reference
def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]
--- tests
assert edit_distance("kitten", "sitting") == 3, "Two substitutions and an insertion"
assert edit_distance("", "abc") == 3 and edit_distance("abc", "") == 3, "Empty strings"
assert edit_distance("flaw", "lawn") == 2, "Delete f, insert n"
assert edit_distance("same", "same") == 0, "Identical strings"
assert [edit_distance(a, b) for a, b in [("intention", "execution"), ("sunday", "saturday"), ("ab", "ba"), ("abc", "xabyc"), ("abcd", "d"), ("banana", "ananas")]] == [5, 3, 2, 2, 3, 2], "Each insertion, deletion and substitution costs 1"
import random
from functools import lru_cache
def by_recursion(a, b):
    @lru_cache(None)
    def go(i, j):  # the distance between the first i letters of a and the first j letters of b
        if i == 0 or j == 0:
            return i + j
        return min(go(i - 1, j) + 1, go(i, j - 1) + 1, go(i - 1, j - 1) + (a[i - 1] != b[j - 1]))
    return go(len(a), len(b))
rng = random.Random(6)
for _ in range(60):
    a, b = ("".join(rng.choice("abc") for _ in range(rng.randint(0, 7))) for _ in range(2))
    assert edit_distance(a, b) == by_recursion(a, b), f"{a!r} to {b!r} takes {by_recursion(a, b)} edits, got {edit_distance(a, b)}"
--- hint
Let `D[i][j]` be the distance between the first `i` characters of `a` and the first `j` of `b`. Then `D[i][j] = min(D[i-1][j] + 1, D[i][j-1] + 1, D[i-1][j-1] + (a[i-1] != b[j-1]))`. You only need the previous row.
--- solution
Dynamic programming fills an $(m + 1) \times (n + 1)$ table in $O(mn)$ time, and keeping one row needs only $O(n)$ memory. Edit distance underlies spelling correction, the word error rate of speech recognisers, and fuzzy matching of entity names.
:::

:::problem
id: algo-heap-complexity
title: Complexity of Top-k with a Heap
difficulty: 1
tags: complexity, heaps
source: Classic
--- prompt
You stream $n$ scores and keep the $k$ largest using a min-heap of size $k$. What is the time complexity?
--- choices
+ $O(n \log k)$
- $O(n \log n)$
- $O(nk)$
- $O(k \log n)$
--- hint
Each of the $n$ items causes at most one push or pop on a heap of size $k$.
--- solution
Each item is compared with the heap's minimum in $O(1)$ and, if larger, replaces it in $O(\log k)$. Total $O(n \log k)$ with $O(k)$ memory, which beats sorting all $n$ items when $k \ll n$ and works on streams that don't fit in memory.
:::

:::problem
id: algo-running-median
title: The Running Median
difficulty: 2
tags: data structures, heaps, streaming
source: Classic
--- prompt
You need the median latency of a stream of requests after every new request arrives. Which data structure supports this efficiently?
--- choices
+ Two heaps: a max-heap for the lower half and a min-heap for the upper half
- A single sorted Python list, re-sorted after every insertion
- A hash map
- A queue
--- hint
The median sits at the boundary between the lower and upper halves.
--- solution
Keep the halves balanced (sizes differ by at most one): each insertion costs $O(\log n)$ and reading the median is $O(1)$ from the heap tops. For approximate percentiles over huge streams, monitoring systems use sketches such as t-digest instead.
:::

:::problem
id: algo-dedupe-complexity
title: Deduplicating a Dataset
difficulty: 1
tags: complexity, hashing, data
source: AIMLify
--- prompt
You need to remove exact duplicate records from 100 million training examples. Which approach has the best expected time complexity?
--- choices
+ Hash each record and keep a set of seen hashes: $O(n)$ expected
- Compare every pair of records: $O(n^2)$
- Sort the records, then scan: $O(n \log n)$, which is always faster than hashing
- Random sampling
--- hint
Set membership checks take constant time on average.
--- solution
Hashing gives expected $O(n)$ time. At this scale you'd hash a normalised form of each record (and shard the work across machines). Near-duplicate detection, important for LLM training data, uses MinHash and locality-sensitive hashing to find similar, not just identical, documents.
:::
