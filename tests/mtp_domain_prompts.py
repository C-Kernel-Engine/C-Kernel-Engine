"""Fixed raw continuation tasks for the Qwen draft transfer experiment."""

# First entry per domain is available for mixed training. Last three are held out.
TASKS = {
    "code": [
        "Write a Python function that counts words in a string.\n\n```python\n",
        "Write a Python function to merge two sorted lists.\n\n```python\n",
        "Write C code to compute the sum of an array of floats.\n\n```c\n",
        "Implement binary search in Python.\n\n```python\n",
        "Write a C function to reverse a string in place.\n\n```c\n",
        "Implement a Python function that groups words by their first letter.\n\n```python\n",
        "Write a C function to count set bits in an unsigned integer.\n\n```c\n",
        "Return a Python unit test for a function named clamp.\n\n```python\n",
    ],
    "systems": [
        "Explain how a branch predictor helps a CPU.\n",
        "Document the difference between a mutex and an atomic counter.\n",
        "Explain how cache lines affect matrix multiplication.\n",
        "Describe why memory bandwidth matters during token generation.\n",
    ],
    "chemistry": [
        "Explain why salt dissolves in water.\n",
        "Explain why ice floats on liquid water.\n",
        "Describe the difference between an ionic bond and a covalent bond.\n",
        "Explain why a fizzy drink goes flat after opening.\n",
    ],
    "biology": [
        "Explain why leaves look green.\n",
        "Explain why trees lose leaves in autumn.\n",
        "Describe the role of roots in a flowering plant.\n",
        "Explain how a butterfly differs from a moth.\n",
    ],
    "cooking": [
        "Describe how to prepare a simple tomato soup.\n",
        "Explain how to make butter chicken at home.\n",
        "Describe a recipe for fluffy pancakes.\n",
        "Explain how to caramelize onions.\n",
    ],
}
PROMPTS = [
    ("test" if i >= len(tasks) - 3 else "train", f"{domain}_{i}", prompt)
    for domain, tasks in TASKS.items()
    for i, prompt in enumerate(tasks)
]
