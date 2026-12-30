"""Local interface for the Sauers/daughter-eim1 poetry sampler."""

from dataclasses import dataclass
import hashlib
import json
import secrets

from menu import choose, heading


SOURCE_SHA256 = "f1afeb0d0acbd0552134c7456c0be9619642d320530636df6fdfe314b4d35dfb"
FILES = ("daughter.py", "config.json", "model.safetensors")


def missing(folder):
    return [name for name in FILES if not (folder / name).is_file()]


def load(folder):
    path = folder / "daughter.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unrecognized daughter.py. Restore the reviewed Daughter EIM1 source.")
    # Execute the verified bytes without adding the model folder to the import path.
    namespace = {"__name__": "daughter"}
    exec(compile(source, str(path), "exec"), namespace)

    import torch
    from safetensors.torch import load_file

    # Thread synchronization dominates this small model's per-character operations.
    torch.set_num_threads(1)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    return namespace["Daughter"](load_file(folder / "model.safetensors"), config)


@dataclass
class Settings:
    prompt: str = "今夜的月"
    length: int = 80
    temperature: float = 0.85
    seed: int | None = None


def number(label, kind, low, high):
    try:
        value = kind(input(f"  {label} ({low} to {high}) > "))
        if low <= value <= high:
            return value
    except ValueError:
        pass
    raise ValueError(f"Enter a number from {low} to {high}.")


def generate(model, settings):
    seed = settings.seed if settings.seed is not None else secrets.randbits(32)
    poem = model.generate("~" + settings.prompt, settings.length, temperature=settings.temperature, seed=seed)
    print(f"\n  Seed {seed}\n\n{poem.removeprefix('~')}\n")


def run(folder, settings):
    try:
        model = load(folder)
    except Exception as error:
        print(f"  Cannot load {folder}: {error}")
        return
    params = sum(value.numel() for value in model.W.values())
    while True:
        heading("PyTorch / Daughter EIM1")
        print(f"  Parameters    {params:,} (CPU)")
        print(f"  Vocabulary    {len(model.vocab)} characters")
        print(f"  Context       {model.c['period']} characters\n")
        seed = "Random" if settings.seed is None else settings.seed
        action = choose({"G": "Generate poem", "E": f"Prompt        {settings.prompt}",
                         "L": f"Length        {settings.length}", "T": f"Temperature   {settings.temperature}",
                         "S": f"Seed          {seed}", "V": "Vocabulary", "B": "Back"}, "Poetry")
        try:
            if action == "B":
                return
            if action == "G":
                generate(model, settings)
            elif action == "E":
                prompt = input("  Opening text (blank for a new poem) > ").lstrip("~")
                unknown = "".join(dict.fromkeys(ch for ch in prompt if ch not in model.id))
                if unknown:
                    print(f"  Unsupported characters: {unknown!r}. Keeping the previous prompt.")
                else:
                    settings.prompt = prompt
            elif action == "L":
                settings.length = number("Characters to generate", int, 1, 1024)
            elif action == "T":
                settings.temperature = number("Temperature", float, 0.01, 5.0)
            elif action == "S":
                value = input("  Seed (blank for random) > ").strip()
                if value and not (value.isdecimal() and len(value) <= 10 and int(value) < 2**32):
                    raise ValueError("Enter an integer from 0 to 4294967295.")
                settings.seed = int(value) if value else None
            elif action == "V":
                for i in range(0, len(model.vocab), 24):
                    print("  " + "".join(model.vocab[i:i + 24]).replace("\n", "\\n"))
        except KeyboardInterrupt:
            print()
        except (ValueError, RuntimeError) as error:
            print(f"  {error}")
