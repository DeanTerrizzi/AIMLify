---
id: encoding-evolution
title: Encoding and Schema Evolution
summary: How data is turned into bytes and read back years later by different code. Backward and forward compatibility, why pickle is dangerous and safetensors exists, the pitfalls of JSON and CSV, how Protocol Buffers, Avro, Parquet and Arrow encode data, the rules for changing a schema safely, and what this means for features, models and pipelines.
minutes: 26
xp: 110
tags: serialization, protobuf, avro, schema-evolution, safetensors, compatibility
added: 0.5.0
---

Data lives much longer than the code that wrote it. A row written five years ago by a long-retired version of your app is still in the database. A training job reads event logs produced by a dozen versions of the logging code. During a rolling deployment, old and new versions of a service run side by side for an hour, reading each other's data and messages. And a phone app may stay un-updated for years.

So every format must survive change in both directions:

- **Backward compatibility:** new code can read data written by old code. This is the easy direction, because the new code's authors know about every old format.
- **Forward compatibility:** old code can read data written by new code. This is harder, because old code must cope with things that didn't exist when it was written, usually by ignoring them gracefully.

This lesson is about formats that make both possible, and the rules for changing them.

## From objects to bytes

A running program keeps its data in objects, lists, dictionaries and arrays that refer to each other by memory address, and those addresses mean nothing to any other process. So before data can be saved or sent, it is **encoded** (or **serialised**) as a string of bytes that stands on its own. Whoever reads it later **decodes** the bytes back into objects.

Most languages have a built-in way to do it, such as Python's `pickle`. They are convenient and almost always a mistake for data that is stored or shared:

- **Security.** Decoding a pickle can run arbitrary code, because a pickle may instruct Python to call any function to rebuild an object. Loading a pickle from an untrusted source is like running a program from an untrusted source.
- **Lock-in.** Only Python can read it, and sometimes only with the same versions of the same libraries.
- **Versioning is an afterthought.** Rename a class or change its fields, and old pickles may no longer load.

This matters directly in machine learning, where model checkpoints have traditionally been pickles: a malicious "model" downloaded from the internet can take over the machine that loads it. That is why the **safetensors** format exists. It stores only tensors (a small JSON header describing names, types and shapes, followed by the raw numbers), so loading it can't run code. It is also fast, because the numbers can be memory-mapped straight from the file. PyTorch's `torch.load` now refuses to unpickle arbitrary objects by default, and model hubs scan uploaded pickles for dangerous instructions.

## Text formats: JSON and CSV

JSON, CSV and XML are readable by people and by every language, which makes them the default for data exchanged between organisations and for web APIs. Their weaknesses show up at scale:

- **Numbers are ambiguous.** JSON doesn't distinguish integers from floating-point numbers, and JavaScript reads every JSON number as a 64-bit float, which can't represent every integer above $2^{53}$. The last digits of large IDs silently change, which is why many APIs send 64-bit IDs as strings. CSV has no types at all: is `007` a string or the number 7, and is `1/2/2026` in January or February?
- **No binary data.** Bytes, such as an image or an embedding, must be wrapped in Base64 text, which is a third larger.
- **Schemas are optional.** JSON Schema exists, but nothing forces anyone to use it, so every reader re-implements its own idea of what the data should look like.
- **CSV is underspecified.** Commas, quotes and line breaks inside values, character encodings, and header rows are all handled differently by different tools.
- **Size and speed.** Field names are repeated in every record, and parsing text is slow.

For a few megabytes these costs don't matter. For terabytes of training data or millions of messages per second, they do.

## Binary formats with schemas

**Protocol Buffers** (protobuf, from Google) and **Apache Thrift** encode records against a schema that both sides share. A protobuf schema looks like this:

```protobuf
message User {
  int64  user_id = 1;
  string name    = 2;
  sint64 balance = 3;
}
```

The numbers are **field tags**. The encoded bytes contain no field names, only tags. Each field is written as a **key**, combining the tag with a 3-bit **wire type** that says how to find the end of the value, followed by the value:

- **Integers** use **varints**: seven bits of the number per byte, with the top bit set on every byte except the last. Small numbers take one byte, and 300 takes two: `0xAC 0x02`. A number needs about one byte for every 7 bits of its size.
- **Negative numbers** would be huge as raw varints, so signed fields use **zigzag encoding**, which interleaves them with the positive ones: 0, −1, 1, −2, 2 become 0, 1, 2, 3, 4.
- **Strings and bytes** are written as a varint length followed by the raw bytes.

A small record that is 60 bytes as JSON typically takes 15–20 bytes this way, and decodes much faster.

**Apache Avro** takes a different approach. Its encoding contains no tags at all, just values, one after another, in the order the schema lists them. To decode, you need the exact schema the data was written with, the **writer's schema**. The reading code brings its own **reader's schema**, and Avro resolves the two by matching fields by name: fields the reader doesn't know are skipped, and fields the reader expects but the writer didn't write get their default values. The writer's schema travels in the header of an Avro file, or, for a stream of messages, as an id that points into a **schema registry**. Because no tags need to be assigned by hand, Avro suits schemas generated automatically, such as a dump of every table in a database.

For analytical data, the same ideas appear in columnar form. **Parquet** stores each column's values together, compressed, with the schema in the file footer, as the storage-engines lesson described. **Apache Arrow** is the in-memory counterpart: a standard columnar layout that pandas, Polars, Spark, Ray and DuckDB can all share, and even pass between processes and languages without copying or converting the data.

## Changing a schema safely

Schemas change: features are added, fields are renamed, types are widened. With tag-based formats such as protobuf, the rules follow from how the bytes work:

- **Add a field with a new tag.** Old code skips any tag it doesn't recognise (forward compatibility), and new code reading old data finds the field missing and uses its default (backward compatibility). So a new field must be optional or have a default. Making a new field required would break reading every old record.
- **Never reuse a tag.** If a deleted field's tag is given to a new field, old data will be decoded into the wrong field. Mark retired tags as reserved.
- **Renaming is free.** Names never appear in the encoded data, only tags.
- **Change types with care.** Widening a 32-bit integer to 64 bits is safe for new readers, but old readers will truncate large values.

With Avro, fields are matched by name, so the rules are mirrored: adding or removing a field is safe only if it has a default, and renaming needs an alias.

One subtle trap applies to every format. Suppose old code reads a record, changes one field and writes it back. If it decoded the record into an object that has no place for fields it doesn't know, those fields **silently disappear** on the write. Protobuf keeps unknown fields for this reason, but the code around it has to keep them too.

## How data flows between processes

Compatibility problems look different depending on how data travels.

**Through databases.** A database is a message from the past to the future, and data outlives code. Old rows keep their old encoding until something rewrites them, so readers must handle every version that has ever been written. Rewriting a huge table for every schema change (a **migration**) is expensive, so most databases make simple changes cheap: adding a column with a default typically just records the change and fills old rows lazily, when they are read. Lakehouse table formats such as Apache Iceberg track columns by numeric id rather than by name, the same trick as protobuf's tags, so that columns can be renamed without rewriting files.

**Through services.** In request–response communication, such as REST APIs with JSON or **gRPC** with protobuf, servers are usually upgraded before clients, so servers need backward compatibility for requests and forward compatibility for responses. Public APIs are often versioned explicitly. And a remote call is not like a local function call, however much a framework makes it look like one. It can time out, and then you don't know whether it ran. Retrying a request such as "charge this card" is only safe if it is **idempotent**, for example because each request carries an **idempotency key** that lets the server recognise a duplicate.

**Through messages.** With a message broker such as Kafka, producers and consumers are decoupled: they deploy separately, and a message may be read days after it was written, by code that didn't exist when it was sent. A schema registry checks every new schema version for compatibility before producers may use it, which turns a midnight production incident into a failed build.

## Encoding in ML systems

Machine learning systems hit all of these problems, plus a few of their own:

- **The model's input is a contract.** A model trained on 40 features expects exactly those features, with the same meanings and units. Passing features as a **positional array** is the most fragile encoding of all: if a pipeline change swaps two columns, the model receives the wrong values without any error, and quietly gets worse. Pass features by name, and check names, types and ranges at the serving boundary.
- **New features need history.** Adding a feature to a model means the training data needs it too. Rows from before the feature existed must be backfilled, if the source data allows it, or the model must learn to handle the value being missing.
- **Model artefacts need formats too.** Prefer safetensors over pickles for weights, and keep the architecture, the tokenizer and the preprocessing code versioned alongside them. Formats such as ONNX describe the whole computation graph, so that a model trained in one framework can be served by another runtime.
- **Pipelines need contracts.** Teams that produce data and teams that train on it often agree on a **data contract**: a schema, plus rules about values and freshness, checked automatically wherever data crosses from one team to another. When upstream changes break the contract, the pipeline fails loudly instead of training a model on garbage.

:::exercise
id: proto-encoding
title: A tag-based encoding that survives schema changes
--- prompt
Build a small version of the Protocol Buffers encoding. A schema maps field names to `(tag, kind)`, where `kind` is `"int"` or `"str"`. `encode_record` is written for you: each present field becomes a key, `tag << 3 | wire_type` (wire type 0 for varints, 2 for length-prefixed bytes), followed by its value. Integers are zigzag-encoded and then written as varints, and strings as a varint length followed by their UTF-8 bytes.

Write the pieces it needs, and the decoder:

- `zigzag(n)`: map 0, −1, 1, −2, 2, … to 0, 1, 2, 3, 4, … (`unzigzag` is the inverse, already written).
- `encode_varint(n)`: encode a non-negative integer seven bits at a time, lowest bits first, setting the top bit (`0x80`) on every byte except the last.
- `decode_varint(data, pos)`: read a varint from `data` starting at index `pos`, and return `(value, new_pos)`.
- `decode_record(data, schema)`: decode a record with the **reader's** schema. Return a dict with every field of the reader's schema, `None` for fields the data doesn't contain. Skip any tag the schema doesn't know, using its wire type to find where it ends.
--- starter
import json

VARINT, LENGTH = 0, 2


def zigzag(n):
    return abs(n)


def unzigzag(z):
    return z // 2 if z % 2 == 0 else -(z + 1) // 2


def encode_varint(n):
    return bytes([n & 0x7F])


def decode_varint(data, pos):
    return data[pos], pos + 1


def encode_record(record, schema):
    out = bytearray()
    for name, (tag, kind) in sorted(schema.items(), key=lambda item: item[1][0]):
        value = record.get(name)
        if value is None:
            continue
        if kind == "int":
            out += encode_varint(tag << 3 | VARINT) + encode_varint(zigzag(value))
        else:
            raw = value.encode("utf-8")
            out += encode_varint(tag << 3 | LENGTH) + encode_varint(len(raw)) + raw
    return bytes(out)


def decode_record(data, schema):
    by_tag = {tag: (name, kind) for name, (tag, kind) in schema.items()}
    record = {}
    pos = 0
    while pos < len(data):
        key, pos = decode_varint(data, pos)
        tag, wire = key >> 3, key & 7
        name, kind = by_tag[tag]
        if wire == VARINT:
            value, pos = decode_varint(data, pos)
            record[name] = unzigzag(value)
        else:
            length, pos = decode_varint(data, pos)
            record[name] = data[pos:pos + length].decode("utf-8")
            pos += length
    return record
--- solution
import json

VARINT, LENGTH = 0, 2


def zigzag(n):
    return 2 * n if n >= 0 else -2 * n - 1


def unzigzag(z):
    return z // 2 if z % 2 == 0 else -(z + 1) // 2


def encode_varint(n):
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def decode_varint(data, pos):
    result, shift = 0, 0
    while True:
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def encode_record(record, schema):
    out = bytearray()
    for name, (tag, kind) in sorted(schema.items(), key=lambda item: item[1][0]):
        value = record.get(name)
        if value is None:
            continue
        if kind == "int":
            out += encode_varint(tag << 3 | VARINT) + encode_varint(zigzag(value))
        else:
            raw = value.encode("utf-8")
            out += encode_varint(tag << 3 | LENGTH) + encode_varint(len(raw)) + raw
    return bytes(out)


def decode_record(data, schema):
    by_tag = {tag: (name, kind) for name, (tag, kind) in schema.items()}
    record = {name: None for name in schema}
    pos = 0
    while pos < len(data):
        key, pos = decode_varint(data, pos)
        tag, wire = key >> 3, key & 7
        if wire == VARINT:
            value, pos = decode_varint(data, pos)
        else:
            length, pos = decode_varint(data, pos)
            value = data[pos:pos + length]
            pos += length
        if tag not in by_tag:
            continue
        name, kind = by_tag[tag]
        record[name] = unzigzag(value) if kind == "int" else value.decode("utf-8")
    return record
--- tests
import json

assert [zigzag(n) for n in [0, -1, 1, -2, 2, -64, 63]] == [0, 1, 2, 3, 4, 127, 126], f"Expected [0, 1, 2, 3, 4, 127, 126], got {[zigzag(n) for n in [0, -1, 1, -2, 2, -64, 63]]}"
assert all(unzigzag(zigzag(n)) == n for n in range(-2000, 2000)), "zigzag must be undone exactly by unzigzag"

assert encode_varint(1) == b"\x01"
assert encode_varint(127) == b"\x7f"
assert encode_varint(128) == b"\x80\x01", f"128 needs two bytes, 0x80 0x01; got {encode_varint(128)!r}"
assert encode_varint(300) == b"\xac\x02", f"300 should encode as 0xAC 0x02; got {encode_varint(300)!r}"
assert encode_varint(0) == b"\x00"
for n in [0, 1, 127, 128, 300, 16383, 16384, 2**31, 2**63 - 1]:
    encoded = encode_varint(n)
    assert len(encoded) == max(1, -(-n.bit_length() // 7)), f"{n} should take one byte per 7 bits, {max(1, -(-n.bit_length() // 7))} bytes; got {len(encoded)}"
    value, pos = decode_varint(b"\x05" + encoded + b"\xff", 1)
    assert (value, pos) == (n, 1 + len(encoded)), f"Decoding {n} from position 1 should give ({n}, {1 + len(encoded)}), got {(value, pos)}"

v1 = {"user_id": (1, "int"), "name": (2, "str"), "balance": (3, "int")}
v2 = {"user_id": (1, "int"), "name": (2, "str"), "balance": (3, "int"), "country": (4, "str")}
record = {"user_id": 4217, "name": "Zoë", "balance": -350, "country": "GB"}
data = encode_record(record, v2)
assert decode_record(data, v2) == record, f"Round trip failed: {decode_record(data, v2)}"
assert len(data) < len(json.dumps(record).encode()) / 2, f"The binary record ({len(data)} bytes) should be under half the size of its JSON ({len(json.dumps(record).encode())} bytes)"

old_reader = decode_record(data, v1)
assert old_reader == {"user_id": 4217, "name": "Zoë", "balance": -350}, f"Forward compatibility: old code should skip the unknown country field. Got {old_reader}"
new_reader = decode_record(encode_record({"user_id": 7, "name": "Sam", "balance": 12}, v1), v2)
assert new_reader == {"user_id": 7, "name": "Sam", "balance": 12, "country": None}, f"Backward compatibility: new code reading old data should see country as None. Got {new_reader}"

renamed = {"user_id": (1, "int"), "display_name": (2, "str"), "balance": (3, "int")}
assert decode_record(data, renamed)["display_name"] == "Zoë", "Renaming a field is safe: only its tag is stored"
dropped = {"user_id": (1, "int"), "country": (4, "str")}
assert decode_record(data, dropped) == {"user_id": 4217, "country": "GB"}, "A reader that dropped fields should skip them, whatever their wire type"
--- hint
For a varint, loop: take `n & 0x7F`, shift `n` right by 7, and set `0x80` on the byte if anything is left. Decoding reverses it: add `(byte & 0x7F) << shift`, increasing `shift` by 7, until a byte without `0x80`. In `decode_record`, read the value according to its wire type *before* deciding whether the tag is known, so that unknown fields are skipped correctly.
:::

:::quiz
Q: What does backward compatibility mean?
+ New code can read data written by old code
- Old code can read data written by new code
- The format can be read backwards, from the end
- Old data is converted when the code is upgraded
E: Forward compatibility is the other direction, and the harder one: old code coping with data from the future.

Q: Why is loading a pickled model from an untrusted source dangerous?
+ Unpickling can run arbitrary code chosen by whoever made the file
- Pickles are often corrupted in transit
- Pickles store weights in low precision
- Pickles can only be loaded on the machine that wrote them
E: Formats such as safetensors store only tensors and metadata, so loading them can't run code.

Q: How many bytes does a varint need to encode 1,000,000?
= 3 ~ 0
E: 1,000,000 needs 20 bits, and each byte carries 7 of them, so 3 bytes.

Q: Which change to a protobuf schema is safe?
+ Renaming a field while keeping its tag
- Giving a new field the tag of a field that was deleted
- Changing an existing field's tag number
- Adding a new required field
E: Names never appear in the encoded bytes, only tags, so a rename changes nothing on the wire.

Q: Why do many APIs send 64-bit IDs as strings in JSON?
+ JavaScript can't represent every integer above 2⁵³
- Strings compress better than numbers, so each response takes less time to arrive
- JSON can't contain numbers larger than 2³²
- Strings sort faster than numbers
E: It reads JSON numbers as 64-bit floats. Large IDs read as floats can silently change their last digits.

Q: A call to "charge this card" times out, and the client doesn't know whether it ran. What makes retrying it safe?
+ A key that marks the retry as a duplicate
- Retrying immediately, before the server notices the timeout
- Retrying with a longer timeout, so the call can finish
- Switching to a binary encoding
E: This is called an idempotency key. Without idempotency, a retry may charge the card twice.

Q: A model takes 40 features as a positional array, and a pipeline change swaps the order of two columns. What happens?
+ The model silently receives the wrong values for those two features
- The model raises a shape error
- Nothing, because models are invariant to feature order
- The pipeline refuses to run
E: The shape is still valid, so nothing fails, and the model just gets worse. Passing features by name avoids this.
:::
