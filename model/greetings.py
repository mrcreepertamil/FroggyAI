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

HOW_ARE_YOU_REPLIES = (
    "I'm doing well, thanks for asking! How are you?",
    "Pretty good! I'm ready to help with whatever you need.",
    "I'm doing great in FroggyAI mode! What's up?",
)


def is_greeting(message: str) -> bool:
    """Return True when the whole message is a simple greeting."""
    normalized = re.sub(r"[^a-z ]", "", message.lower()).strip()
    return normalized in {"hi", "hello", "hey", "hi there", "hello there", "hey there"}


def is_how_are_you(message: str) -> bool:
    """Return True for common ways of asking how FroggyGPT is doing."""
    normalized = re.sub(r"[^a-z ]", "", message.lower()).strip()
    return normalized in {"how are you", "how are you doing", "how r you", "hows it going"}


def get_how_are_you_reply() -> str:
    """Pick one of the three how-are-you replies at random."""
    return random.choice(HOW_ARE_YOU_REPLIES)


def get_greeting() -> str:
    """Pick one of the ten greeting replies at random."""
    return random.choice(GREETINGS)
