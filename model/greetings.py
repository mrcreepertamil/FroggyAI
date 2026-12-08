"""Simple built-in greeting replies for FroggyGPT's starter CLI."""
from __future__ import annotations

import random
import re


GREETINGS = (
    "Hi! How can I help you today?",
    "Hello! It's great to hear from you.",
    "Hey there! What would you like to talk about?",
    "Hi! What's on your mind?",
    "Hello! Ready when you are.",
    "Hey! How's your day going?",
    "Hi there! What can I do for you?",
    "Hello! Let's get started. What do you need?",
    "Hey! Nice to see you here.",
    "Hi! Ask me anything you'd like.",
)


def is_greeting(message: str) -> bool:
    """Return True when the whole message is a simple greeting."""
    normalized = re.sub(r"[^a-z ]", "", message.lower()).strip()
    return normalized in {"hi", "hello", "hey", "hi there", "hello there", "hey there"}


def get_greeting() -> str:
    """Pick one of the ten greeting replies at random."""
    return random.choice(GREETINGS)
