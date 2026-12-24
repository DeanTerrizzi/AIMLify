---
id: first-program
title: Your First Python Program
summary: Run real Python in the app, nothing to install. Values, types, variables, arithmetic and f-strings, and how to read an error message without panic.
minutes: 15
xp: 55
tags: python from zero, variables, types
added: 0.5.0
---

Python is the language of machine learning: almost every library, tutorial and job uses it. It reads almost like English, and you can run it right here: AIMLify carries a full Python inside the app, so there's nothing to install.

## Hello, world

A program is a list of instructions the computer follows from top to bottom. Here is the classic first one:

```python
print("Hello, world!")
```

`print` is a **function** (a named action), and the text in quotes is a **string**. Try it in the sandbox below: press **Run**, then change the message and run it again.

:::widget python-sandbox
{"code": "# Lines starting with # are comments: Python ignores them.\nprint(\"Hello, world!\")\n\n# Python is also a calculator:\nprint(7 * 6)\nprint(2 ** 10)        # 2 to the power 10\n\n# Store a value in a variable, then use it:\nexamples = 1200\ncorrect = 1074\naccuracy = correct / examples\nprint(f\"Accuracy: {accuracy:.1%}\")\n", "label": "Hello, world"}
:::

## Values and types

Every value in Python has a **type**, which decides what you can do with it:

| Type | Examples | What it is |
|---|---|---|
| `int` | `3`, `-12`, `1_000_000` | whole numbers |
| `float` | `3.0`, `0.25`, `1e-3` | numbers with a decimal point |
| `str` | `"cat"`, `'loss'` | text, in single or double quotes |
| `bool` | `True`, `False` | yes/no values |

You can ask for any value's type with `type(3.0)`, which gives `float`.

## Variables

A **variable** is a name attached to a value. The `=` sign means "store this value under this name", not "is equal to":

```python
learning_rate = 0.01
epochs = 20
learning_rate = learning_rate / 2   # take the old value, halve it, store it again
```

Names may contain letters, digits and underscores but can't start with a digit. Python style uses `lower_case_with_underscores`, and good names say what the value means: `num_examples` beats `n2`.

## Arithmetic

| Operator | Meaning | Example | Result |
|---|---|---|---|
| `+ - *` | add, subtract, multiply | `3 * 4` | `12` |
| `/` | divide (always gives a float) | `7 / 2` | `3.5` |
| `//` | whole-number division | `7 // 2` | `3` |
| `%` | remainder | `7 % 2` | `1` |
| `**` | power | `2 ** 3` | `8` |

The usual order of operations applies, and brackets override it.

## Printing nicely with f-strings

Put an `f` before a string and anything in `{curly braces}` is replaced by its value:

```python
loss = 0.123456
print(f"epoch {epochs}: loss {loss:.3f}")   # epoch 20: loss 0.123
```

After a colon you can add a **format**: `.3f` means three decimal places, `.1%` shows a fraction as a percentage, and `,` adds thousands separators.

## Errors are normal

Everyone's code fails, constantly. When it does, Python prints a **traceback**. Read it from the **bottom line up**: the last line names the error and usually tells you exactly what's wrong.

```text
Traceback (most recent call last):
  File "<exec>", line 3, in <module>
NameError: name 'acuracy' is not defined
```

Here, line 3 used a misspelled name. Fix the typo and run again. Learning to read the last line calmly is half of programming.

:::exercise
id: py0-accuracy
title: Your first function
--- prompt
Complete `accuracy_percent(correct, total)` so it returns the percentage of correct answers, rounded to one decimal place. For example, 1074 correct out of 1200 is `89.5`.

Use `/` to divide and the built-in `round(value, 1)` to round. Replace the line `return 0` with your answer.
--- starter
def accuracy_percent(correct, total):
    # Work out the fraction correct, turn it into a percentage, and round it.
    return 0
--- solution
def accuracy_percent(correct, total):
    return round(correct / total * 100, 1)
--- tests
assert accuracy_percent(1074, 1200) == 89.5, "1074 out of 1200 is 89.5%"
assert accuracy_percent(1, 3) == 33.3, "Round to one decimal place: 1/3 is 33.3%"
assert accuracy_percent(50, 50) == 100.0, "All correct is 100%"
--- hint
The fraction is `correct / total`. Multiply by 100 for a percentage, then `round(..., 1)`.
:::

:::quiz
Q: What does 7 // 2 give in Python?
= 3
E: // is whole-number division: 7 divided by 2 is 3 with remainder 1.

Q: What does 7 % 2 give?
= 1
E: % gives the remainder after division.

Q: Which type is the value 3.0?
- int
+ float
- str
- bool
E: Anything with a decimal point is a float, even if the fractional part is zero.

Q: Your program fails with a long traceback. Where should you look first?
+ The last line, which names the error
- The first line, which is where the program stopped
- Nowhere: restart the app
- The middle line, which is the one that matters
E: Python lists where the error happened, then ends with the error type and message. Start reading from the bottom.

Q: In Python, what does learning_rate = 0.01 do?
+ Stores 0.01 under the name learning_rate
- Checks whether learning_rate equals 0.01
- Prints 0.01
- Creates a function called learning_rate
E: A single = is assignment. Comparing for equality uses ==.
:::
