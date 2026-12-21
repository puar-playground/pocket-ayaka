"""Where the text frontend finds its files: text/assets/ here; a model repo on Hugging Face keeps them in its own
assets/ folder and calls set_dir before the first use (modeling_pocket_ayaka.py)."""
import os

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


def set_dir(folder):
    global DIR
    DIR = folder


def asset_path(name):
    return os.path.join(DIR, name)
