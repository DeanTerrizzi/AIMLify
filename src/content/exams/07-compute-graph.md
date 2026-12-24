---
track: compute-graph
title: Compute Graph exam
minutes: 45
questions: 27
coding: 1
coding_points: 3
pass: 70
---
This exam covers the systems underneath machine learning: data systems, batch and stream processing, frameworks and compilers, GPU programming, efficient models, and distributed training and serving. Many questions ask for a number worked out from a rule of thumb, so keep a calculator or a Python prompt nearby. Expect one coding task.

:::topic data-systems cg-data-systems Data systems
Q: A web request fans out to 100 backend servers in parallel and must wait for all of them. Each backend is slower than its 99th-percentile latency 1% of the time, independently. What fraction of web requests hit at least one slow backend?
= 0.634 ~ 0.01
E: $1 - 0.99^{100} \approx 0.634$. Fanning out turns each server's rare slow response into the common case, which is why tail latency, not the average, decides how fast large systems feel.

Q: A server handles requests one at a time, taking 10 ms each on average, and requests arrive at random (an M/M/1 queue). At 90% utilisation, what is the mean time a request spends in the system, in milliseconds?
= 100
E: The mean time in system is the service time divided by $1 - \rho$: $10 / (1 - 0.9) = 100$ ms. At 50% it would be 20 ms. Waits grow sharply as utilisation approaches 1, which is why systems are run with headroom.

Q: Which workload suits a storage engine built on an LSM-tree better than one built on a B-tree?
+ A write-heavy workload, because writes go to an in-memory table and are flushed as sorted files written sequentially, with merging done in the background
- A workload of many small updates to the same few rows that must be read back immediately
- A read-heavy workload where every read must touch exactly one page on disk
- A workload with no writes at all
E: B-trees update pages in place and usually read faster; LSM-trees turn random writes into sequential ones at the cost of compaction and of checking several files on reads.

Q: In an LSM-tree, what does a Bloom filter on each sorted file let the engine do?
+ Skip files that certainly don't contain the key being looked up
- Find the exact position of a key inside a file without reading the rest of it
- Compress the keys in each file
- Decide when to merge files
E: The filter can say "maybe here" wrongly, but never "not here" wrongly. Without the filters, a lookup for a missing key would have to read every level. A filter with about 10 bits per key gives roughly a 1% false positive rate.

Q: Why are column-oriented formats such as Parquet fast for analytical queries?
+ A query reads only the columns it needs, and the values of one column are similar, so they compress well and can be processed in batches
- They keep each row's fields together, so a whole row is read at once
- They store data in memory instead of on disk
- They index every column automatically
E: An analytical query typically scans a few columns of billions of rows. A row store would read every column of every row.

Q: Why is loading a model checkpoint saved with Python's pickle risky when the file comes from someone else?
+ Unpickling can run arbitrary code embedded in the file, while formats such as safetensors store only tensors and metadata
- Pickle files lose precision when they are loaded
- Pickle cannot store tensors larger than 2 GB
- Pickle files can only be read by the Python version that wrote them
E: Pickle reconstructs objects by calling functions named in the file, and an attacker can name any function. Treat a pickle from an untrusted source like an untrusted program.

Q: A team stores events as Protocol Buffers. Which schema change can old and new code both read safely?
+ Adding a new field with a new tag number
- Reusing the tag number of a field that was deleted last year
- Changing an existing field's tag number
- Changing a field's type from string to int64
E: Old readers skip tags they don't know and new readers use a default when a field is missing. Fields are identified by tag numbers, so reusing or changing a tag makes old data decode as the wrong field.

Q: A user edits their profile, reloads the page, and sees the old version, because the read went to a follower that hadn't yet received the change. Which guarantee prevents exactly this?
+ Read-your-writes consistency
- Monotonic reads
- Consistent prefix reads
- Eventual consistency
E: It can be provided by reading recently edited data from the leader, or by having followers wait until they've caught up with the user's last write.

Q: A leaderless key-value store keeps $n = 5$ copies of each value, and a write succeeds once $w = 3$ copies acknowledge it. What is the smallest number of copies $r$ a read must ask to be sure of including at least one copy with the latest successful write?
= 3
E: Every read set must overlap every write set: $w + r > n$, so $r > 2$, which gives $r = 3$.

Q: Data is sharded with hash(key) mod $N$ over $N$ machines. Why does that cause trouble when a machine is added?
+ Nearly every key's remainder changes, so most keys must move
- The hash function has to be changed whenever a machine is added
- Hashing can't spread keys evenly over more than a few machines
- New machines receive no keys until the next restart
E: With mod $N$, about $N/(N+1)$ of all keys move, when only about $1/(N+1)$ need to. Moving most of the data at once is slow and risky. Fixed partitions (many more partitions than machines) or consistent hashing move only what the new machine takes over.

Q: A bank requires that a customer's two accounts together never go below zero. Two withdrawals, one from each account, run at the same time under snapshot isolation. Each checks the combined balance, sees enough money, and commits. The rule is now broken. What is this anomaly, and what prevents it?
+ Write skew; only serialisable isolation prevents it in general
- A dirty read; read committed isolation prevents it
- A lost update; an atomic increment prevents it
- A phantom read; a unique index prevents it
E: The two transactions update different rows, so snapshot isolation sees no conflict, yet together they break a rule involving both rows. Serialisable isolation, or explicitly locking the rows the check reads, prevents it.

Q: A worker holds a lease to write to a file. It pauses for 30 seconds in garbage collection, its lease expires, and a second worker takes over. Then the first worker wakes up and writes. What prevents the stale write?
+ A fencing token, which the storage checks on every write
- A longer lease, so that no pause in garbage collection can outlast it
- Checking the system clock before writing, to see if the lease is still valid
- Retrying the write until it succeeds, and then telling the second worker
E: Each lease comes with a number that increases, and the storage rejects writes with a lower number than one it has already seen. The paused worker can't know it was paused, so it can't protect itself. The protection has to come from the storage, which sees the token numbers.

Q: What does the CAP theorem actually say?
+ When the network is partitioned, a system must choose between staying linearisable and letting every node keep answering requests
- A system can have at most two of consistency, availability and partition tolerance at any time
- Distributed databases cannot be consistent
- Adding replicas always lowers availability
E: Partitions aren't optional, so the choice only arises when one happens. The theorem says nothing about latency, which is often the trade-off that matters day to day.

Q: In Raft, when is a log entry committed?
+ When the leader has stored it on a majority of the servers
- When every server has stored it
- When the leader has written it to its own disk
- When the client acknowledges the response
E: A majority means any future leader, which needs votes from a majority, must have the entry. That's what makes committed entries survive failover.
:::

:::topic dataflow cg-dataflow Batch and stream processing
Q: What happens in the shuffle stage of a MapReduce job?
+ All the values for each key are brought to the same reducer
- Input files are split randomly between mappers
- Reducers send their results back to the mappers
- Records are shuffled into random order, which removes any bias from the input
E: Mapper outputs are partitioned by key, sorted and copied across the network. The shuffle is usually the most expensive part of a job, which is why joins and aggregations are planned around avoiding or shrinking it.

Q: When is a broadcast hash join the best way to join two datasets in a distributed engine?
+ When one side is small enough to fit in every worker's memory
- When both sides are very large and already sorted by the join key
- When the join key is highly skewed on both sides
- Never, because broadcasting always costs more than shuffling does
E: The small side is copied to all the workers, and the large side is joined where it sits, without a shuffle. Joining a billion events with a table of a few thousand countries is the classic case.

Q: A join on user_id runs slowly because one bot account produces 30% of all events, and one task gets all of them. What is a standard fix?
+ Split the hot key by adding a random salt to it
- Add more workers, so that each task has less of the data to process
- Sort the data by user_id before the join, so that matches are adjacent
- Increase the memory of every task, so that the large one fits in RAM
E: More workers don't help, because one key still goes to one task. Salting spreads the hot key over several tasks. The matching rows on the other side are copied once per salt value.

Q: How does a log-based broker such as Kafka differ from a traditional message queue?
+ Messages are kept in logs for a while, so they can be read again
- Each message is deleted as soon as one consumer has read and acknowledged it
- Messages are stored only in memory
- It delivers messages in random order to balance load
E: Each consumer group tracks its own position in the partitioned logs. Replay is what makes logs useful for ML: a new feature pipeline can read the history from the start.

Q: In Kafka, which messages are guaranteed to be read in the order they were written?
+ Messages within the same partition
- All messages in a topic
- Messages with the same timestamp
- Messages from different producers
E: To keep all the events for one user in order, use the user id as the message key, so they all go to the same partition.

Q: A consumer processes a message and then crashes before recording its new position. After restarting, it processes the message again. What makes that harmless?
+ Making the processing idempotent, so repeats change nothing
- Restarting the consumer faster, before the broker notices the crash
- Recording the position before processing, so that it's never repeated
- Using a larger partition
E: For example, write each result under a key derived from the message. Recording the position first would turn this into at-most-once delivery, losing messages after a crash. At-least-once delivery plus idempotent processing gives effectively exactly-once results.

Q: An application saves each order to its database and then publishes an event to Kafka. Why is that risky?
+ If the process crashes between the two writes, or two writes race, the database and the event stream disagree for good
- Kafka can't store order events
- Publishing an event is slower than writing to the database
- The database can only be written by one process
E: This is the dual-write problem. Change data capture, which reads the database's own log, or an outbox table written in the same transaction avoids it.

Q: What does log compaction keep in a topic?
+ The latest message for each key
- Only messages from the last seven days
- A compressed copy of every message
- One message per partition, chosen at random when it's full
E: A compacted topic is a table in stream form: a new consumer reads it from the start and ends up with the current value of every key.

Q: Why do stream processors usually group events into windows by event time rather than by the time the processor saw them?
+ Late events still count in the window when they happened
- Processing time isn't available in streaming systems that use several machines
- Event time is always earlier than processing time
- It is cheaper to compute
E: A phone that was offline for an hour can upload its events late. By processing time they'd land in the wrong hour. With event time, results don't depend on network delays or restarts.

Q: What is a watermark in stream processing?
+ A claim that no earlier events are still expected
- A marker that shows which messages each consumer has read so far
- The maximum number of events a window can hold before it closes
- A checksum used to detect corrupted events
E: Once the watermark reaches time $T$, windows ending before $T$ can be finalised. Watermarks trade completeness against latency. Events that arrive after the watermark are late: they are dropped, sent elsewhere, or trigger a corrected result.

Q: A dashboard shows, every minute, the number of clicks in the previous 5 minutes. Which kind of window is that?
+ A hopping window, 5 minutes long and advancing every minute
- A tumbling window of 5 minutes
- A tumbling window of 1 minute
- A session window that closes after 5 minutes without clicks
E: Tumbling windows don't overlap; hopping windows do, so each click is counted in several windows.

Q: Windows are 10 minutes long and start every 2 minutes. In how many windows does each event appear?
= 5
E: The window length divided by the step: $10 / 2 = 5$.

Q: You build training data for a fraud model from a feature store. Why must each transaction's features be looked up as of that transaction's timestamp?
+ Later values leak information from the future
- Older feature values are more accurate, because they've been checked
- The feature store can only return values at specific timestamps
- It makes the join faster, because fewer rows have to be compared
E: A point-in-time join gives each example only what was known when the prediction would have been made, so offline training matches online serving.
:::

:::topic frameworks cg-frameworks Frameworks and compilers
Q: A loss depends on a million parameters. Why do frameworks compute its gradient with reverse mode rather than forward mode?
+ Reverse mode needs one backward pass; forward mode needs a million
- Forward mode can't handle nonlinear functions, such as activations and softmax
- Reverse mode uses less memory
- Forward mode is less accurate
E: Forward mode needs one pass per parameter. Reverse mode does pay in memory, because it has to keep the forward pass's intermediate values for the backward pass.

Q: Forward mode computes Jacobian–vector products. What does one reverse-mode pass compute?
+ A vector–Jacobian product, $v^\top J$
- The full Jacobian
- The Hessian
- The determinant of the Jacobian
E: With a scalar loss and $v = 1$, $v^\top J$ is the gradient. Each operation in a framework only needs a rule for its own vector–Jacobian product.

Q: In forward-mode differentiation with dual numbers, you evaluate $f(x) = x^2 + 3x$ at $x = 2 + \varepsilon$, where $\varepsilon^2 = 0$. What is the coefficient of $\varepsilon$ in the result?
= 7
E: $(2 + \varepsilon)^2 + 3(2 + \varepsilon) = 10 + 7\varepsilon$. The coefficient is $f'(2) = 2 \cdot 2 + 3 = 7$.

Q: Why do gradient checks use the central difference $(f(x+h) - f(x-h))/2h$ rather than $(f(x+h) - f(x))/h$?
+ Its error shrinks like $h^2$ instead of like $h$, so it's far more accurate at the same step size
- It needs fewer function evaluations
- It works for functions that aren't differentiable
- It avoids rounding error entirely
E: The first-order error terms cancel. Too small an $h$ still brings back rounding error, so use float64 and an $h$ around $10^{-5}$.

Q: You trace a function with example inputs to build a graph. The function contains `if x.sum() > 0:`. What goes wrong?
+ The trace records only the branch taken for the example, so later inputs silently follow that branch too
- Tracing fails with an error
- Both branches are recorded and run every time
- The function runs faster but gives a slightly different answer
E: torch.compile guards against this by checking conditions and recompiling or breaking the graph; JAX makes you write the branch with `lax.cond`.

Q: What causes a graph break in torch.compile?
+ Code that the compiler can't capture, such as printing a value
- A model with more than one layer, because each is compiled separately
- Running on more than one GPU
- Using a learning-rate schedule, which changes a constant at each step
E: The graph is split there, and ordinary Python runs in between. Each break leaves smaller graphs with fewer chances to fuse. The compiler's explain tools list where breaks happen and why.

Q: A model compiled with torch.compile keeps recompiling during training. What is a likely cause?
+ The input shapes keep changing from batch to batch
- The learning rate is too high, so the weights change too quickly
- The model has too many parameters for one compiled version to hold
- The data is shuffled each epoch, so no batch ever appears twice
E: The compiled code guards against shapes it wasn't built for, and each new shape fails that check. Padding to a few fixed lengths, or marking the dimension as dynamic, keeps the number of compiled versions small.

Q: Three element-wise operations run on a tensor of $N$ values. Without fusion, each reads its input from memory and writes its output. Fused into one kernel, the input is read once and the result written once. By what factor does fusion cut the memory traffic?
= 3
E: Unfused: 3 reads and 3 writes, $6N$ values. Fused: $2N$. Element-wise operations are limited by memory traffic, so their time drops by about the same factor.

Q: What problem do CUDA graphs solve?
+ The CPU's cost of launching many small kernels one by one
- Running out of GPU memory when a model's graph is larger than the memory itself
- The lack of a picture of the model to use in debugging
- The GPU's inability to run Python code
E: A CUDA graph records the launches once and replays them all with one call. They help most in small-batch inference, such as decoding one token at a time, where kernels are tiny.

Q: A network has $n$ layers. With activation checkpointing that keeps every $\sqrt{n}$-th layer's activations and recomputes the others during the backward pass, how do memory and compute change?
+ Activation memory grows like $\sqrt{n}$ instead of $n$, for roughly one extra forward pass of compute
- Activation memory becomes constant, at no extra compute
- Activation memory halves, for twice the compute
- Activation memory is unchanged, but the backward pass is faster
E: Each segment is recomputed once from its checkpoint during the backward pass, so the extra cost is about one forward pass.

Q: PyTorch says plenty of memory is free in total, yet an allocation still fails with an out-of-memory error. What is the likely cause?
+ Fragmentation: no single free block is large enough
- The GPU's memory is faulty
- Garbage collection: Python's collector is disabled on the GPU
- Placement: the model's gradients are stored in the CPU's memory
E: Varying tensor sizes make it worse. Settings such as expandable segments, or keeping shapes fixed, reduce it.

Q: Why can an in-place operation such as `x.relu_()` break the backward pass?
+ It can destroy a value that autograd saved for later
- In-place operations can't run on a GPU, so the tensor moves to the CPU
- In-place operations are never differentiable, so the gradient stops
- They create a copy of `x` that autograd can't find later
E: Every tensor has a version counter that in-place operations increase. If a saved tensor's version has changed by the time the backward pass needs it, PyTorch stops with an error.
:::

:::topic gpu cg-gpu GPU programming
Q: A CUDA kernel is launched with blocks of 256 threads. What is the global index, blockIdx.x × blockDim.x + threadIdx.x, of thread 5 in block 3?
= 773
E: $3 \times 256 + 5 = 773$.

Q: Half the threads of a warp take the `if` branch and half take the `else` branch. What happens?
+ The warp runs both branches, one after the other
- The two halves run at the same time on two different groups of cores
- The `else` branch is skipped
- The warp splits into two warps for good
E: Threads not on the current branch are switched off, so it takes as long as both branches together. Branches that depend on data cost the most when threads in the same warp disagree. Branches that are uniform across a warp cost almost nothing.

Q: Why does a GPU need many more threads in flight than it has arithmetic units?
+ While some wait for memory, others can use the arithmetic units
- Each thread can do only one operation in its lifetime, so many are needed
- Threads are cheaper than arithmetic units
- More threads make each memory load faster, because they share the request
E: GPUs hide latency with parallelism where CPUs use big caches and speculation. Occupancy is the fraction of the maximum number of warps that are resident.

Q: A GPU's memory delivers 3 TB/s with a latency of about 600 ns. By Little's law, how many megabytes must be in flight at once to sustain the full bandwidth?
= 1.8 ~ 0.05
E: Data in flight = bandwidth × latency $= 3 \times 10^{12} \times 600 \times 10^{-9} = 1.8 \times 10^6$ bytes. That's why a kernel needs many loads outstanding, not one at a time.

Q: Thread $i$ of a warp reads `a[i * 32]` from a float array instead of `a[i]`. Why is that much slower?
+ The 32 reads fall in 32 different memory segments
- Multiplying the index costs many cycles on a GPU's integer units
- The array is copied for each thread before it can use a stride
- Reading with a stride skips the cache and goes through the CPU
E: When consecutive threads read consecutive addresses, the hardware combines the reads into a few wide transactions. That's called coalesced access.

Q: A warp reads a column of a 32 × 32 tile of floats stored row by row in shared memory. Why is the tile often declared as 32 × 33 instead?
+ Otherwise a whole column would sit in the same memory bank
- To leave room for a header row
- Shared memory must be allocated in odd sizes
- The extra column holds one more element for the bias of each of the 32 outputs
E: Shared memory has 32 banks, and element $(r, c)$ of a 32-wide row-major tile sits in bank $c$, so the 32 reads of a column happen one after another. With 33 columns it sits in bank $(r + c) \bmod 32$.

Q: In a tiled matrix multiply, each block loads $T \times T$ tiles of both inputs into shared memory and reuses them. How does the arithmetic intensity, FLOPs per byte read from main memory, depend on $T$?
+ It grows in proportion to $T$, because each value loaded is used $T$ times
- It is the same for every $T$
- It falls as $T$ grows, because bigger tiles take longer to load
- It grows with $T^2$
E: Bigger tiles mean more reuse, up to the limits of shared memory and registers.

Q: A GPU does 312 TFLOP/s in bf16 and reads memory at 2 TB/s. Below roughly what arithmetic intensity, in FLOPs per byte, is a kernel limited by memory bandwidth?
= 156 ~ 5
E: The ridge point of the roofline is the peak compute divided by the bandwidth: $312 / 2 = 156$ FLOPs per byte.

Q: Why does a matrix multiply of size 4,097 often run noticeably slower than one of size 4,096?
+ One extra row needs a whole extra row of nearly empty tiles
- 4,097 is a prime number, which GPUs can't split between their cores
- The extra row doesn't fit in memory
- The GPU switches to double precision whenever a matrix size is odd
E: Odd sizes also break the memory alignment that fast kernels need. That's why model dimensions are usually multiples of 64 or 128, and why vocabularies are padded.

Q: What is the main reason FlashAttention is faster than a straightforward attention implementation?
+ It never writes the full score matrix to main memory
- It approximates attention with a low-rank matrix of scores
- It skips the half of the keys that have the lowest scores
- It computes attention in 4-bit integers instead of in floats
E: It works on tiles held in on-chip memory, using an online softmax. FlashAttention computes exact attention. It does slightly more arithmetic than the standard version, but it is limited by memory traffic, and it cuts that traffic sharply.

Q: To compute a softmax over a row in pieces, which running values does the online softmax keep?
+ The largest value so far, and the sum of exponentials relative to it
- The running sum of the raw values
- Every value seen so far, sorted, so that the largest can be found at the end
- The mean and variance of the values
E: When a new maximum $m'$ appears, the sum is rescaled by $e^{m - m'}$. Subtracting the maximum keeps the exponentials from overflowing, and rescaling makes the result exact.

Q: You time a large matrix multiply in PyTorch with `time.time()` before and after the call and get 0.05 ms. What went wrong?
+ The call returned before the GPU had finished the work
- The matrix was too small to time
- `time.time()` measures only CPU time, which excludes all GPU work
- PyTorch cached the result from an earlier call with the same inputs
E: GPU work is launched asynchronously, so synchronise before reading the clock, or use CUDA events. Warm up first as well. The first calls include one-off costs such as choosing kernels and allocating memory.

Q: nvidia-smi shows 100% GPU utilisation. Why doesn't that mean the GPU is working at full speed?
+ It only shows that some kernel was running
- It counts memory use, and a full memory says nothing of speed
- It averages over all the GPUs in the machine, busy or not
- It is only updated once a minute, so it misses short pauses
E: The number is the share of time at least one kernel was running, not how much of the GPU's compute it used. A single tiny kernel running all the time shows 100%. Model FLOPs utilisation, the useful FLOPs per second divided by the peak, is a better measure.

Q: A 7-billion-parameter model trains at 3,000 tokens per second per GPU. Taking 6 FLOPs per parameter per token and a peak of 1,000 TFLOP/s per GPU, what is the model FLOPs utilisation, as a fraction?
= 0.126 ~ 0.005
E: $6 \times 7 \times 10^9 \times 3{,}000 = 1.26 \times 10^{14}$ FLOP/s, and $1.26 \times 10^{14} / 10^{15} = 0.126$, so 12.6%.
:::

:::topic efficient cg-efficient Efficient models
Q: What does 2:4 structured sparsity require, and why is it popular?
+ At least 2 zeros in every 4 weights, which tensor cores can skip
- Exactly 2 of every 4 layers removed
- Weights stored in 2 or 4 bits
- Half the attention heads in every layer removed, which halves the model's latency
E: Because recent GPUs skip those zeros, the sparsity turns into real speed. Unstructured sparsity, with zeros scattered anywhere, rarely runs faster on GPUs: dense kernels still multiply the zeros, and sparse kernels only pay off at very high sparsity.

Q: What does the lottery ticket hypothesis claim?
+ A dense network holds a small one that trains just as well
- Every pruned network performs as well as the original
- Random initialisation doesn't matter for networks that are large enough
- The best model is always found by trying many different random seeds
E: The small network has to be trained alone from the same initial weights. Frankle and Carbin (2019) found such subnetworks by training, pruning by magnitude and rewinding the weights. For large networks, rewinding to an early point in training works better than rewinding to the start.

Q: A 4096 × 4096 weight matrix is replaced by the product of a 4096 × 256 matrix and a 256 × 4096 matrix. What fraction of the original parameters does that keep?
= 0.125
E: $2 \times 4096 \times 256 / 4096^2 = 512 / 4096 = 0.125$.

Q: What does the Eckart–Young theorem say about the truncated SVD?
+ It's the best approximation of its rank
- It gives an approximation within a factor of 2 of the best
- It only works for square matrices with no zero singular values
- The error is always the largest discarded singular value, whatever the norm
E: In the Frobenius norm its error is the square root of the sum of the squares of the discarded singular values. In the spectral norm the error is the largest discarded singular value. Data-aware methods do better in practice by weighting the error by the inputs the layer actually sees.

Q: Why does knowledge distillation train the student on the teacher's softened probabilities instead of only the true labels?
+ The other probabilities show which classes resemble each other
- Soft targets make the loss easier to compute
- The true labels are often wrong
- It lets the student have more parameters than the teacher without overfitting
E: Hinton and others (2015) called this information "dark knowledge". A temperature above 1 brings out the small probabilities.

Q: An int8 affine quantiser maps real values in $[-1, 3]$ onto the integers 0 to 255. What is its scale, the real value of one integer step?
= 4/255 ~ 1%
E: The range is $3 - (-1) = 4$, split into 255 steps: $4/255 \approx 0.0157$.

Q: For the same quantiser, which integer stands for the real value 0?
= 64
E: The zero point is $\mathrm{round}(1 / (4/255)) = \mathrm{round}(63.75) = 64$. Zero must be exactly representable, because padding and ReLU outputs produce many exact zeros.

Q: Why is quantising a large language model's activations to int8 harder than quantising its weights?
+ A few channels hold far larger values than the rest
- Activations are always negative
- Activations change during training, but the weights stay the same
- Activations are stored in a different format from the weights
E: One scale for the whole tensor wastes most of the integer range on those outliers. LLM.int8 keeps the outlier channels in 16-bit; SmoothQuant moves the difficulty into the weights with a per-channel rescaling; rotations spread outliers across channels.

Q: How does GPTQ differ from rounding each weight to its nearest quantised value?
+ It adjusts the remaining weights to make up for each error
- It trains the model again from scratch in the lower precision
- It removes the smallest weights first, then rounds all the others
- It rounds each weight up rather than to the nearest allowed value
E: It works a column at a time, using second-order information from calibration data. Errors that cancel on real inputs matter more than errors in each weight. GPTQ minimises the error in the layer's outputs.

Q: Quantisation schemes use one scale per output channel of the weights, or per token of the activations, but not one scale per input channel. Why?
+ A scale on the shared inner dimension can't be taken out of the sum
- Input channels are always the same size
- Per-input-channel scales would take more memory than the quantised weights do
- Hardware can only store one scale per tensor
E: $\sum_k (s_k a_{ik}) b_{kj}$ has a different $s_k$ in every term, so it isn't a scale times an integer sum. Scales on the rows of $X$ and the columns of $W$ can be applied afterwards.

Q: On a microcontroller with 256 KB of RAM, what usually decides whether a vision model can run?
+ The peak memory of the activations alive at once
- The total number of weights, which must all fit in RAM at once
- The number of layers
- The clock speed of the processor, which sets the frame rate
E: The weights can stay in flash memory, but activations need RAM. Designs for microcontrollers shrink the early, high-resolution layers or run them patch by patch to cut that peak.

Q: What does MinHash estimate for two documents, each treated as a set of overlapping word sequences (shingles)?
+ How much the two sets overlap
- The edit distance between the two documents
- The cosine similarity of their word counts
- Whether one document was copied from the other
E: It estimates their Jaccard similarity: under a random hash function, the probability that both sets have the same minimum equals it. With locality-sensitive hashing on top, near-duplicates can be found among billions of documents without comparing every pair.

Q: The GPUs and servers for a training run use 100 MWh. The data centre's power usage effectiveness (PUE) is 1.2, and the grid emits 0.4 kg of CO₂ per kWh. How many tonnes of CO₂ is that?
= 48
E: $100 \times 1.2 = 120$ MWh $= 120{,}000$ kWh, and $120{,}000 \times 0.4 = 48{,}000$ kg, or 48 tonnes.

Q: Roughly how valuable is repeating training data for a large language model, compared with fresh data?
+ Nearly as good for up to about 4 passes, then worth less and less
- Worthless after a single pass, because the model has already seen every token
- Always as good as fresh data
- Harmful, because it always makes the model worse
E: Muennighoff and others (2023) measured this. It matters for languages and domains where text is scarce.
:::

:::topic distributed cg-distributed Distributed training and serving
Q: A link has a latency of 5 µs and a bandwidth of 50 GB/s. How long does sending 1 MB take, in microseconds?
= 25
E: Time = latency + size / bandwidth $= 5 + 10^6 / (50 \times 10^9)$ s $= 5 + 20 = 25$ µs. Small messages are dominated by latency, large ones by bandwidth.

Q: A ring all-reduce sums 1 GB of gradients over 8 GPUs. How many gigabytes does each GPU send?
= 1.75
E: Each GPU sends $2(p - 1)/p$ times the data: $2 \times 7/8 \times 1 = 1.75$ GB. That's close to twice the data however many GPUs there are, which is why the ring is bandwidth-optimal.

Q: How can an all-reduce be built from other collectives?
+ A reduce-scatter followed by an all-gather
- A broadcast to every GPU, followed by a reduce
- An all-to-all followed by a broadcast
- A gather on one GPU, followed by a scatter to all
E: The first leaves each GPU with the sum of one shard, and the second shares out those shards. Sharded training uses the two halves separately: FSDP all-gathers parameters before using them and reduce-scatters gradients afterwards.

Q: Training with Adam in mixed precision, how many bytes per parameter do the model states take: bf16 weights and gradients, plus fp32 master weights and two fp32 Adam moments?
= 16
E: $2 + 2 + 4 + 4 + 4 = 16$ bytes, so a 7-billion-parameter model needs 112 GB before counting any activations. That's why sharding the states across GPUs matters.

Q: What does FSDP (ZeRO stage 3) shard across the GPUs, and what does it cost?
+ All the model states, for about 1.5 times the communication
- Only the optimizer states, for no more communication than before
- The batch of data, which plain data parallelism leaves unsharded
- The activations, at the cost of computing each of them twice
E: The model states are the parameters, gradients and optimizer states. Each layer's parameters are all-gathered just before use. Memory per GPU for the model states falls by the number of GPUs, and the extra communication can be overlapped with computation.

Q: In Megatron-style tensor parallelism of a transformer's MLP, the first weight matrix is split by columns and the second by rows. Why that way round?
+ The nonlinearity then needs no communication between the GPUs
- It halves the number of parameters
- It lets each GPU process a different batch while sharing the same weights
- Splitting by rows is always faster
E: Each GPU applies it to its own slice of the hidden layer, and the block needs only one all-reduce in the forward pass. Splitting the first matrix by rows would leave partial sums that must be added before the nonlinearity, costing an extra all-reduce.

Q: Why is tensor parallelism usually kept within one node, with data or pipeline parallelism across nodes?
+ It communicates inside every layer, so it needs the fastest links
- It doesn't work across nodes at all, because each has its own memory
- Nodes have only one GPU each
- Pipeline parallelism needs more memory, which only extra nodes can give
E: Data and pipeline parallelism communicate less often, so they tolerate the slower links between nodes. Matching each kind of parallelism to the link it can tolerate is the core of laying out a large training job.

Q: A pipeline has 4 stages, and each batch is split into 12 micro-batches. What fraction of the time is spent in the pipeline bubble, $(p-1)/(m+p-1)$?
= 0.2
E: $3 / (12 + 3) = 0.2$. More micro-batches shrink the bubble, at the cost of smaller matrix multiplies per micro-batch.

Q: Each of 10,000 GPUs fails on average once every 50,000 hours. How often, in hours, does the job see a failure somewhere?
= 5
E: Failure rates add up: $10{,}000 / 50{,}000 = 0.2$ failures per hour, one every 5 hours.

Q: Young's rule sets the time between checkpoints to $\sqrt{2CM}$, where $C$ is the time to save a checkpoint and $M$ the mean time between failures. With $C = 2$ minutes and $M = 300$ minutes, what interval is that, in minutes?
= 34.6 ~ 0.5
E: $\sqrt{2 \times 2 \times 300} = \sqrt{1200} \approx 34.6$ minutes. Faster, asynchronous checkpoints make it sensible to save more often.

Q: Why does one shared queue feeding 10 servers give shorter waits than 10 separate queues, one per server, at the same load?
+ No server sits idle while a request waits
- A shared queue processes several requests in parallel
- Separate queues use more memory, which slows each server
- A shared queue drops slow requests before they hold up others
E: With separate queues, a request can wait behind a slow one while another server is free. Pooling is one of the most reliable results in queueing theory.

Q: A load balancer picks two servers at random and sends each request to the less busy one. Why does that help so much compared with one random choice?
+ It avoids the worst pile-ups for the cost of just one more probe
- It doubles the number of servers
- It guarantees that every server gets exactly the same load over a long enough time
- It sends each request to both servers
E: The busiest server's load drops from about $\log n / \log \log n$ to about $\log \log n$, nearly as good as checking every server. It's called the power of two choices. A third random choice adds very little.

Q: Why do some language-model serving systems run prefill and decoding on separate pools of GPUs?
+ The two are limited by different things and get in each other's way
- Prefill needs a different model from decoding, and both can't fit on one GPU
- Decoding can't run on GPUs
- It halves the size of the KV cache, because each pool stores half of it
E: Prefill is limited by compute and decoding by memory bandwidth, and long prefills stall other requests' decoding. Separate pools can each be sized and tuned for their phase. The cost is moving each request's KV cache from the prefill pool to the decoding pool.

Q: A GPU costs 2 dollars an hour and produces 1,000 output tokens per second. What does a million output tokens cost, in dollars?
= 0.556 ~ 0.01
E: A million tokens take 1,000 seconds, which is $1000/3600 \approx 0.278$ hours, and $0.278 \times 2 \approx 0.556$ dollars.

Q: A service promises 99.9% successful requests over 30 days. Right now 1.44% of requests fail. What is the burn rate of its error budget?
= 14.4
E: The error budget is 0.1% of requests, so failing at 1.44% spends it $1.44 / 0.1 = 14.4$ times faster than allowed. At that rate, the whole month's budget is gone in about 2 days.
:::

:::exercise
id: exam-cg-online-softmax
title: Combine softmax pieces
--- prompt
To compute a softmax over a long row in pieces, keep a state for each piece: its largest value $m$ and $s = \sum_i e^{x_i - m}$. `state(x)` computes that state for a list of numbers.

Write `combine(a, b)`, which merges two states `a = (m_a, s_a)` and `b = (m_b, s_b)` into the state of both pieces together. It must not overflow for large values such as 1,000.
--- starter
import math


def state(x):
    m = max(x)
    return (m, sum(math.exp(v - m) for v in x))


def combine(a, b):
    # TODO
    return (max(a[0], b[0]), a[1] + b[1])
--- solution
import math


def state(x):
    m = max(x)
    return (m, sum(math.exp(v - m) for v in x))


def combine(a, b):
    m = max(a[0], b[0])
    return (m, a[1] * math.exp(a[0] - m) + b[1] * math.exp(b[0] - m))
--- tests
import math

x = [0.5, 2.0, -1.0, 3.0, 1.5]
m, s = combine(state(x[:2]), state(x[2:]))
assert m == 3.0, 'the new maximum is the larger of the two'
assert math.isclose(s, sum(math.exp(v - 3.0) for v in x)), 'each sum must be rescaled to the new maximum'
big = [1000.0, 1001.0, 999.0]
m, s = combine(state(big[:1]), state(big[1:]))
assert math.isclose(m + math.log(s), 1001 + math.log(1 + math.exp(-1) + math.exp(-2))), 'large values must not overflow'
acc = state(x[:1])
for v in x[1:]:
    acc = combine(acc, state([v]))
assert math.isclose(acc[0] + math.log(acc[1]), math.log(sum(math.exp(v) for v in x))), 'combining one value at a time gives the log-sum-exp'
m, s = combine((3.0, 1.2), (1.0, 5.0))
assert m == 3.0 and math.isclose(s, 1.2 + 5 * math.exp(-2)), 'take the larger of the two maxima, and rescale only the other sum'
:::

:::exercise
id: exam-cg-quantize
title: An affine quantiser
--- prompt
Write `quantize(x, bits=8)`, which quantises a NumPy array to unsigned integers.

1. Stretch the range to include zero: `lo = min(x.min(), 0)` and `hi = max(x.max(), 0)`.
2. The scale is `(hi - lo) / (2**bits - 1)`, and the zero point is `round(-lo / scale)`.
3. Each code is `round(x / scale) + zero`, clipped to `0 .. 2**bits - 1`.

Return `(q, scale, zero)`, where `q` is an integer array and `zero` a Python int. A code turns back into a real value as `(q - zero) * scale`.
--- starter
import numpy as np


def quantize(x, bits=8):
    # TODO
    x = np.asarray(x, dtype=float)
    scale = np.abs(x).max() / (2 ** (bits - 1) - 1)
    return np.round(x / scale).astype(np.int64), scale, 0
--- solution
import numpy as np


def quantize(x, bits=8):
    x = np.asarray(x, dtype=float)
    lo, hi = min(x.min(), 0.0), max(x.max(), 0.0)
    levels = 2 ** bits - 1
    scale = (hi - lo) / levels
    zero = int(round(-lo / scale))
    q = np.clip(np.round(x / scale) + zero, 0, levels).astype(np.int64)
    return q, scale, zero
--- tests
import numpy as np

x = np.array([-1.0, 0.0, 0.5, 3.0])
q, scale, zero = quantize(x)
assert np.isclose(scale, 4 / 255), 'the range [-1, 3] is split into 255 steps'
assert zero == 64, 'the zero point is round(1 / scale), which is 64'
assert np.issubdtype(q.dtype, np.integer) and q.min() >= 0 and q.max() <= 255, 'codes are integers from 0 to 255'
assert (q[1] - zero) * scale == 0.0, 'zero comes back exactly'
assert np.all(np.abs((q - zero) * scale - x) <= scale / 2 + 1e-9), 'every value comes back within half a step'
q, scale, zero = quantize(np.array([2.0, 4.0, 6.0]), bits=4)
assert zero == 0 and np.isclose(scale, 6 / 15), 'the range is stretched down to 0, so positive data has zero point 0'
assert list(q) == [5, 10, 15]
:::

:::exercise
id: exam-cg-ring
title: Consistent hashing
--- prompt
Write `owner(key, nodes)` using consistent hashing. `point(s)` places a string on a ring of positions from 0 to $2^{32} - 1$. Place every node on the ring by its name, and place the key by its own name. The owner is the first node at or after the key's position, going round the ring; if there is none, wrap round to the node with the smallest position.

With this rule, adding a node moves only the keys that the new node takes over.
--- starter
import hashlib


def point(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % 2 ** 32


def owner(key, nodes):
    # TODO
    return sorted(nodes)[point(key) % len(nodes)]
--- solution
import hashlib
from bisect import bisect_left


def point(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % 2 ** 32


def owner(key, nodes):
    ring = sorted((point(n), n) for n in nodes)
    i = bisect_left([p for p, _ in ring], point(key))
    return ring[i % len(ring)][1]
--- tests
keys = [f'user-{i}' for i in range(2000)]
nodes = ['a', 'b', 'c', 'd']
ring = sorted((point(n), n) for n in nodes)
for k in keys[:50]:
    expected = next((n for p, n in ring if p >= point(k)), ring[0][1])
    assert owner(k, nodes) == expected, 'the owner is the first node at or after the key, wrapping round'
before = {k: owner(k, nodes) for k in keys}
after = {k: owner(k, nodes + ['e']) for k in keys}
moved = [k for k in keys if before[k] != after[k]]
assert moved and all(after[k] == 'e' for k in moved), 'adding a node only moves keys onto the new node'
without_c = {k: owner(k, ['a', 'b', 'd']) for k in keys}
assert all(without_c[k] == before[k] for k in keys if before[k] != 'c'), 'removing a node only moves the keys it held'
:::
