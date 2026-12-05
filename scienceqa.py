import copy
import hashlib
import json
import re
import string
from io import BytesIO

import numpy as np
import pandas as pd
from PIL import Image


def read_data(path):
    df = pd.read_parquet(path)
    df = df.loc[df.task == "closed choice"].reset_index(drop=True)
    if len(df) != 2004:
        raise ValueError("Expected 2004 ScienceQA closed-choice validation rows")
    ordered = [(r.question, list(r.choices)) for r in df.itertuples()]
    checksum = hashlib.sha256(json.dumps(ordered).encode()).hexdigest()
    if checksum != "f36b20aa0997728a8b6d4e732720a86b5c76c0c899051a60ce0e8f911164eb7e":
        raise ValueError("ScienceQA question/option order differs from the reference manifest")
    return df


def sample_ids(model, seed, n):
    if model == "siglip":
        ids = np.random.RandomState(seed).choice(2004, size=n, replace=False)
    else:
        ids = np.random.default_rng(seed).choice(2004, size=n, replace=False)
    return np.sort(ids)


def load_image_from_cell(x):
    if isinstance(x, dict):
        if "bytes" in x and x["bytes"] is not None:
            return Image.open(BytesIO(x["bytes"])).convert("RGB")
        if "path" in x and x["path"]:
            return Image.open(x["path"]).convert("RGB")
    if isinstance(x, bytes):
        return Image.open(BytesIO(x)).convert("RGB")
    if isinstance(x, str):
        return Image.open(x).convert("RGB")
    raise ValueError(f"Unsupported image type: {type(x)}")


def normalize_choices(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    return list(x)


def parse_answer(text: str, num_choices: int) -> str:
    if text is None:
        return ""
    valid = set(string.ascii_uppercase[:num_choices])
    t = text.strip()
    m = re.search(r"\b([A-Z])\b", t.upper())
    if m and m.group(1) in valid:
        return m.group(1)
    m = re.search(r"ANSWER\s*[:\-]?\s*([A-Z])", t.upper())
    if m and m.group(1) in valid:
        return m.group(1)
    if t and t[0].upper() in valid:
        return t[0].upper()
    return ""


def build_prompt_scienceqa(row, image_token: str) -> str:
    choices = normalize_choices(row["choices"])
    lines = [f"{string.ascii_uppercase[i]}. {c}" for i, c in enumerate(choices)]
    return (
        f"{image_token}\n"
        f"Question: {row['question']}\n"
        "Choices:\n"
        + "\n".join(lines)
        + "\nAnswer with the option letter only."
    )


def build_scienceqa_text(row, conv_templates, conv_template):
    choices = normalize_choices(row["choices"])
    lines = [f"{string.ascii_uppercase[i]}. {c}" for i, c in enumerate(choices)]
    prompt = (
        f"Question: {row['question']}\n"
        "Choices:\n"
        + "\n".join(lines)
        + "\nAnswer with the option letter only."
    )
    conv = copy.deepcopy(conv_templates[conv_template])
    conv.append_message(conv.roles[0], prompt)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()


def build_prompt(row):
    choices = normalize_choices(row["choices"])
    lines = []
    for i, c in enumerate(choices):
        lines.append(f"{string.ascii_uppercase[i]}. {c}")

    return (
        "USER: <image>\n"
        f"Question: {row['question']}\n"
        "Choices:\n"
        + "\n".join(lines)
        + "\nAnswer with the option letter only.\n"
        "ASSISTANT:"
    )


def build_question_text(row):
    choices = row["choices"]
    lines = []
    for i, c in enumerate(choices):
        lines.append(f"{string.ascii_uppercase[i]}. {c}")

    text = (
        f"Question: {row['question']}\n"
        "Choices:\n"
        + "\n".join(lines)
    )
    return text
